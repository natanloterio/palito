//! HTTP side of `palito pull`: Hugging Face metadata, resumable downloads and
//! sha256 verification.
//!
//! The token (`HF_TOKEN`, else the file `hf auth login` writes) goes only to
//! the Hugging Face host; reqwest drops `Authorization` on the redirect to the
//! CDN. A token that Hugging Face rejects is retried once without it, so a
//! stale login never blocks a public model.

use super::{
    DEFAULT_ENDPOINT, exit,
    progress::Progress,
    store::{lock_name, partial_name},
};
use crate::cli_ui::{fail, human_size};
use palito::{Error, Result};
use reqwest::{
    StatusCode,
    blocking::{Client, RequestBuilder, Response},
    header,
    redirect::Policy,
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const REGISTRY_TIMEOUT: Duration = Duration::from_secs(3);
const RETRIES: u32 = 5;
const CHUNK: usize = 1 << 20;
/// Free space kept on top of the download itself.
const DISK_MARGIN: u64 = 512 << 20;

/// `PALITO_OFFLINE=1` or `HF_HUB_OFFLINE=1`.
pub(crate) fn offline() -> bool {
    ["PALITO_OFFLINE", "HF_HUB_OFFLINE"]
        .iter()
        .any(|name| std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0"))
}

fn ollama_endpoint() -> String {
    std::env::var("PALITO_OLLAMA_REGISTRY")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| super::DEFAULT_OLLAMA_REGISTRY.into())
        .trim_end_matches('/')
        .to_owned()
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_ENDPOINT.into())
        .trim_end_matches('/')
        .to_owned()
}

fn host_of(url: &str) -> &str {
    url.split("://").nth(1).unwrap_or(url).split('/').next().unwrap_or("")
}

fn token() -> Option<String> {
    if let Ok(token) = std::env::var("HF_TOKEN") {
        return Some(token).filter(|t| !t.trim().is_empty()).map(|t| t.trim().to_owned());
    }
    let home = std::env::var_os("HF_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|h| h.join(".cache").join("huggingface")))?;
    let token = fs::read_to_string(home.join("token")).ok()?;
    Some(token.trim().to_owned()).filter(|t| !t.is_empty())
}

fn network_error(error: &reqwest::Error) -> Error {
    let mut detail = error.to_string();
    let mut source = std::error::Error::source(error);
    while let Some(inner) = source {
        detail = inner.to_string();
        source = inner.source();
    }
    let host = error.url().map_or_else(|| host_of(&endpoint()).to_owned(), |u| {
        u.host_str().unwrap_or_default().to_owned()
    });
    Error::Invalid(format!(
        "could not reach {host}: {detail}\n  \
         hint: check your connection or proxy (HTTPS_PROXY); downloaded models work offline, see 'palito list'"
    ))
}

fn ensure_online() -> Result<()> {
    if offline() {
        return Err(Error::Invalid(
            "offline mode is on (PALITO_OFFLINE or HF_HUB_OFFLINE), so nothing can be downloaded\n  \
             hint: unset it to download, or use a model from 'palito list'"
                .into(),
        ));
    }
    Ok(())
}

/// Small text file (the registry), with a short timeout.
pub(crate) fn fetch_text(url: &str) -> Result<String> {
    let client = Client::builder()
        .timeout(REGISTRY_TIMEOUT)
        .user_agent(user_agent())
        .build()
        .map_err(|e| network_error(&e))?;
    let response = client.get(url).send().map_err(|e| network_error(&e))?;
    if !response.status().is_success() {
        return Err(Error::Invalid(format!("{url}: HTTP {}", response.status())));
    }
    response.text().map_err(|e| network_error(&e))
}

fn user_agent() -> String {
    format!("palito/{}", env!("CARGO_PKG_VERSION"))
}

/// Hugging Face calls with optional auth and the stale-token fallback.
pub(crate) struct Hub {
    endpoint: String,
    token: Option<String>,
    cdn_override: Option<(String, Vec<std::net::SocketAddr>)>,
    /// Follows redirects (downloads).
    client: Client,
    /// Stops at the first response (HEAD metadata lives on the redirect).
    no_redirect: Client,
}

/// A resolved Ollama tag: either a single GGUF model blob or a v2 sharded
/// safetensors manifest (`application/vnd.ollama.image.tensor`).
pub(crate) enum OllamaResolved {
    Gguf(Remote),
    Safetensors(Box<super::safetensors::OllamaSafetensorsManifest>),
}

/// A file on Hugging Face, from a HEAD on its resolve URL.
#[derive(Debug)]
pub(crate) struct Remote {
    pub(crate) url: String,
    pub(crate) commit: Option<String>,
    pub(crate) size: Option<u64>,
    /// LFS files carry their sha256 as the linked ETag.
    pub(crate) sha256: Option<String>,
}

fn has_usable_global_ipv6() -> bool {
    let Ok(sock) = std::net::UdpSocket::bind("[::]:0") else {
        return false;
    };
    if sock.connect("[2606:4700:4700::1111]:80").is_err() {
        return false;
    }
    match sock.local_addr() {
        Ok(std::net::SocketAddr::V6(addr)) => (addr.ip().segments()[0] & 0xe000) == 0x2000,
        _ => false,
    }
}

impl Hub {
    pub(crate) fn new() -> Result<Self> {
        ensure_online()?;
        let ep = endpoint();
        let force_v4 = !host_of(&ep).starts_with('[') && !has_usable_global_ipv6();
        let build = |policy| {
            let mut b = Client::builder()
                .connect_timeout(CONNECT_TIMEOUT)
                .timeout(None)
                .redirect(policy)
                .user_agent(user_agent());
            if force_v4 {
                b = b.local_address(std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED));
            }
            b.build().map_err(|e| network_error(&e))
        };
        Ok(Self {
            endpoint: ep,
            token: token(),
            cdn_override: None,
            client: build(Policy::limited(10))?,
            no_redirect: build(Policy::none())?,
        })
    }

    /// Probes the redirect CDN host of `sample_blob_url`. If all system-DNS IPv4
    /// addresses for `*.r2.cloudflarestorage.com` time out (ISP anycast blackhole),
    /// pins healthy Cloudflare R2 edge IPs while keeping full TLS SNI/cert & sha256 verification.
    pub(crate) fn with_probed_cdn(&self, sample_blob_url: &str) -> Result<Self> {
        use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream, ToSocketAddrs};
        if !sample_blob_url.starts_with("https://") {
            return self.build_worker_with_override(self.cdn_override.clone());
        }
        let mut cdn_override = self.cdn_override.clone();
        if cdn_override.is_none()
            && let Ok(resp) = self.no_redirect.get(sample_blob_url).send()
            && resp.status().is_redirection()
            && let Some(loc) = resp.headers().get(header::LOCATION).and_then(|v| v.to_str().ok())
        {
            let cdn_host = host_of(loc);
            if cdn_host.ends_with(".r2.cloudflarestorage.com") {
                let sys_ok = (cdn_host, 443u16)
                    .to_socket_addrs()
                    .ok()
                    .into_iter()
                    .flatten()
                    .filter(|a| a.is_ipv4())
                    .any(|addr| {
                        TcpStream::connect_timeout(&addr, Duration::from_millis(1500)).is_ok()
                    });
                if !sys_ok {
                    let candidates = [
                        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(162, 159, 140, 98)), 443),
                        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(162, 159, 141, 50)), 443),
                    ];
                    let healthy: Vec<SocketAddr> = candidates
                        .into_iter()
                        .filter(|addr| {
                            TcpStream::connect_timeout(addr, Duration::from_millis(1500)).is_ok()
                        })
                        .collect();
                    if !healthy.is_empty() {
                        cdn_override = Some((cdn_host.to_owned(), healthy));
                    }
                }
            }
        }
        self.build_worker_with_override(cdn_override)
    }

    /// Creates a dedicated HTTP client with its own async I/O reactor for one
    /// parallel shard-download worker so large streaming transfers never block
    /// sibling workers' TLS handshakes.
    pub(crate) fn new_shard_worker(&self) -> Result<Self> {
        self.build_worker_with_override(self.cdn_override.clone())
    }

    fn build_worker_with_override(
        &self,
        cdn_override: Option<(String, Vec<std::net::SocketAddr>)>,
    ) -> Result<Self> {
        let force_v4 = !host_of(&self.endpoint).starts_with('[') && !has_usable_global_ipv6();
        let mut cb = Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(None)
            .redirect(Policy::limited(10))
            .user_agent(user_agent());
        let mut nb = Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .redirect(Policy::none())
            .user_agent(user_agent());
        if force_v4 {
            let v4 = std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED);
            cb = cb.local_address(v4);
            nb = nb.local_address(v4);
        }
        if let Some((ref host, ref addrs)) = cdn_override {
            cb = cb.resolve_to_addrs(host, addrs);
            nb = nb.resolve_to_addrs(host, addrs);
        }
        Ok(Self {
            endpoint: self.endpoint.clone(),
            token: self.token.clone(),
            cdn_override,
            client: cb.build().map_err(|e| network_error(&e))?,
            no_redirect: nb.build().map_err(|e| network_error(&e))?,
        })
    }

    fn send(&self, make: impl Fn(Option<&str>) -> RequestBuilder) -> Result<Response> {
        let token = self.token.as_deref();
        let response = make(token).send().map_err(|e| network_error(&e))?;
        // A rejected token must not hide a public file.
        if token.is_some() && response.status() == StatusCode::UNAUTHORIZED {
            return make(None).send().map_err(|e| network_error(&e));
        }
        Ok(response)
    }

    fn authorized(&self, request: RequestBuilder, token: Option<&str>) -> RequestBuilder {
        match token {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    }

    fn check_status(&self, response: &Response, what: &str, repo: &str) -> Result<()> {
        let status = response.status();
        if status.is_success() || status.is_redirection() {
            return Ok(());
        }
        let page = format!("{}/{repo}", self.endpoint);
        Err(match status {
            StatusCode::NOT_FOUND | StatusCode::UNAUTHORIZED => fail(
                exit::NOT_FOUND,
                format!(
                    "{what} not found on Hugging Face (or it is private or gated)\n  \
                     hint: names are case-sensitive: {page}\n  \
                     hint: for gated repos, accept the terms on the website and log in with 'hf auth login' (or set HF_TOKEN)"
                ),
            ),
            StatusCode::FORBIDDEN => fail(
                exit::AUTH,
                format!(
                    "access denied to {what}\n  hint: accept the model's terms at {page}, then try again"
                ),
            ),
            _ => Error::Invalid(format!(
                "Hugging Face answered HTTP {status} for {what}\n  hint: try again in a moment"
            )),
        })
    }

    /// Files of a repo at a revision.
    pub(crate) fn list_files(&self, repo: &str, revision: &str) -> Result<Vec<String>> {
        let url = format!("{}/api/models/{repo}/revision/{revision}", self.endpoint);
        let response = self.send(|t| self.authorized(self.client.get(&url), t))?;
        self.check_status(&response, &format!("repo {repo}"), repo)?;
        let body: serde_json::Value = response.json().map_err(|e| network_error(&e))?;
        Ok(body["siblings"]
            .as_array()
            .map(|files| {
                files.iter().filter_map(|f| f["rfilename"].as_str().map(str::to_owned)).collect()
            })
            .unwrap_or_default())
    }

    /// Resolves an Ollama OCI manifest (`ollama:<model>:<tag>`) to either its GGUF model blob
    /// or its v2 sharded safetensors plan.
    pub(crate) fn ollama_resolve(&self, model: &str, tag: &str) -> Result<OllamaResolved> {
        let base = ollama_endpoint();
        let ns_model = if model.contains('/') {
            model.to_owned()
        } else {
            format!("library/{model}")
        };
        let url = format!("{base}/v2/{ns_model}/manifests/{tag}");
        let response = self
            .client
            .get(&url)
            .header(
                header::ACCEPT,
                "application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json, application/json",
            )
            .send()
            .map_err(|e| network_error(&e))?;
        let status = response.status();
        if !status.is_success() {
            let page = format!("https://ollama.com/{}", if model.contains('/') { model.to_owned() } else { format!("library/{model}") });
            return Err(match status {
                StatusCode::NOT_FOUND | StatusCode::UNAUTHORIZED => fail(
                    exit::NOT_FOUND,
                    format!(
                        "ollama:{model}:{tag} not found on Ollama registry\n  hint: check available tags at {page}"
                    ),
                ),
                StatusCode::FORBIDDEN => fail(
                    exit::AUTH,
                    format!("access denied to ollama:{model}:{tag} at {url}"),
                ),
                _ => Error::Invalid(format!(
                    "Ollama registry answered HTTP {status} for ollama:{model}:{tag}"
                )),
            });
        }
        let body: serde_json::Value = response.json().map_err(|e| network_error(&e))?;
        let layers = body["layers"]
            .as_array()
            .ok_or_else(|| Error::Invalid(format!("invalid Ollama manifest for ollama:{model}:{tag}")))?;
        if let Some(layer) = layers.iter().find(|l| {
            l["mediaType"].as_str() == Some("application/vnd.ollama.image.model")
        }) {
            let digest = layer["digest"]
                .as_str()
                .ok_or_else(|| Error::Invalid(format!("missing layer digest for ollama:{model}:{tag}")))?;
            let sha256 = digest
                .strip_prefix("sha256:")
                .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
                .map(|h| h.to_ascii_lowercase())
                .ok_or_else(|| Error::Invalid(format!("invalid sha256 digest '{digest}' for ollama:{model}:{tag}")))?;
            let size = layer["size"].as_u64();
            let blob_url = format!("{base}/v2/{ns_model}/blobs/sha256:{sha256}");
            return Ok(OllamaResolved::Gguf(Remote {
                url: blob_url,
                commit: Some(sha256.clone()),
                size,
                sha256: Some(sha256),
            }));
        }

        let has_safetensors = layers.iter().any(|l| {
            l["mediaType"].as_str() == Some("application/vnd.ollama.image.tensor")
        });
        if has_safetensors {
            let blobs_base = format!("{base}/v2/{ns_model}/blobs");
            let mf = super::safetensors::OllamaSafetensorsManifest::from_manifest_json(
                blobs_base, &body, model, tag,
            )?;
            return Ok(OllamaResolved::Safetensors(Box::new(mf)));
        }

        Err(fail(
            exit::NOT_FOUND,
            format!(
                "ollama:{model}:{tag} cannot be pulled as GGUF: manifest contains no application/vnd.ollama.image.model GGUF layer"
            ),
        ))
    }

    pub(crate) fn open_blob_stream(&self, url: &str, what: &str) -> Result<Response> {
        let response = self.client.get(url).send().map_err(|e| network_error(&e))?;
        let status = response.status();
        if !status.is_success() {
            return Err(Error::Invalid(format!(
                "{} answered HTTP {status} while fetching {what}",
                host_of(url)
            )));
        }
        Ok(response)
    }

    pub(crate) fn fetch_verified_blob_into(
        &self,
        url: &str,
        expected_sha: &str,
        expected_size: Option<u64>,
        what: &str,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let mut attempt = 0u32;
        loop {
            out.clear();
            if let Some(sz) = expected_size {
                let want_cap = sz as usize;
                if out.capacity() < want_cap {
                    out.reserve(want_cap - out.capacity());
                }
            }
            let res = (|| -> std::result::Result<(), Fetch> {
                let mut response = self
                    .client
                    .get(url)
                    .send()
                    .map_err(|e| Fetch::Retry(network_error(&e)))?;
                let status = response.status();
                if status.is_server_error() {
                    return Err(Fetch::Retry(Error::Invalid(format!("HTTP {status}"))));
                }
                if !status.is_success() {
                    return Err(Fetch::Fatal(Error::Invalid(format!(
                        "{} answered HTTP {status} while fetching {what}",
                        host_of(url)
                    ))));
                }
                response
                    .read_to_end(out)
                    .map_err(|e| Fetch::Retry(Error::Invalid(format!("connection lost ({e})"))))?;
                if let Some(sz) = expected_size
                    && (out.len() as u64) < sz
                {
                    return Err(Fetch::Retry(Error::Invalid(
                        "connection closed early".into(),
                    )));
                }
                Ok(())
            })();

            match res {
                Ok(()) => break,
                Err(Fetch::Fatal(e)) => return Err(e),
                Err(Fetch::Retry(e)) if attempt >= RETRIES => {
                    return Err(Error::Invalid(format!(
                        "download of {what} failed after {RETRIES} retries: {e}"
                    )));
                }
                Err(Fetch::Retry(_)) => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_secs(1 << (attempt - 1)));
                }
            }
        }
        let digest = hex(&Sha256::digest(&*out));
        if !digest.eq_ignore_ascii_case(expected_sha) {
            out.clear();
            return Err(fail(
                exit::CHECKSUM,
                format!(
                    "checksum mismatch for {what}\n  expected sha256 {expected_sha}\n  got      sha256 {digest}"
                ),
            ));
        }
        Ok(())
    }

    pub(crate) fn fetch_verified_blob_bytes(
        &self,
        url: &str,
        expected_sha: &str,
        expected_size: Option<u64>,
        what: &str,
    ) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        self.fetch_verified_blob_into(url, expected_sha, expected_size, what, &mut buf)?;
        Ok(buf)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fetch_verified_blob_to_file(
        &self,
        url: &str,
        expected_sha: &str,
        expected_size: Option<u64>,
        what: &str,
        path: &Path,
        downloaded_bytes: &std::sync::atomic::AtomicU64,
        progress_mtx: &std::sync::Mutex<&mut Progress>,
    ) -> Result<File> {
        use std::sync::atomic::Ordering;
        let mut attempt = 0u32;
        loop {
            let mut written_this_try = 0u64;
            let res = (|| -> std::result::Result<(File, String), Fetch> {
                let mut response = self
                    .client
                    .get(url)
                    .send()
                    .map_err(|e| Fetch::Retry(network_error(&e)))?;
                let status = response.status();
                if status.is_server_error() {
                    return Err(Fetch::Retry(Error::Invalid(format!("HTTP {status}"))));
                }
                if !status.is_success() {
                    return Err(Fetch::Fatal(Error::Invalid(format!(
                        "{} answered HTTP {status} while fetching {what}",
                        host_of(url)
                    ))));
                }
                let mut file = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .read(true)
                    .truncate(true)
                    .open(path)
                    .map_err(io_fatal)?;
                let mut hasher = Sha256::new();
                let mut buf = vec![0u8; CHUNK];
                loop {
                    let n = match response.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => n,
                        Err(e) => {
                            return Err(Fetch::Retry(Error::Invalid(format!(
                                "connection lost ({e})"
                            ))));
                        }
                    };
                    file.write_all(&buf[..n]).map_err(io_fatal)?;
                    hasher.update(&buf[..n]);
                    written_this_try += n as u64;
                    let cur = downloaded_bytes.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
                    if let Ok(mut p) = progress_mtx.try_lock() {
                        p.set(cur);
                    }
                }
                if let Some(sz) = expected_size
                    && written_this_try < sz
                {
                    return Err(Fetch::Retry(Error::Invalid(
                        "connection closed early".into(),
                    )));
                }
                Ok((file, hex(&hasher.finalize())))
            })();

            match res {
                Ok((file, digest)) => {
                    if !digest.eq_ignore_ascii_case(expected_sha) {
                        let _ = fs::remove_file(path);
                        return Err(fail(
                            exit::CHECKSUM,
                            format!(
                                "checksum mismatch for {what}\n  expected sha256 {expected_sha}\n  got      sha256 {digest}"
                            ),
                        ));
                    }
                    return Ok(file);
                }
                Err(Fetch::Fatal(e)) => {
                    downloaded_bytes.fetch_sub(written_this_try, Ordering::Relaxed);
                    let _ = fs::remove_file(path);
                    return Err(e);
                }
                Err(Fetch::Retry(e)) if attempt >= RETRIES => {
                    downloaded_bytes.fetch_sub(written_this_try, Ordering::Relaxed);
                    let _ = fs::remove_file(path);
                    return Err(Error::Invalid(format!(
                        "download of {what} failed after {RETRIES} retries: {e}"
                    )));
                }
                Err(Fetch::Retry(_)) => {
                    downloaded_bytes.fetch_sub(written_this_try, Ordering::Relaxed);
                    attempt += 1;
                    std::thread::sleep(Duration::from_secs(1 << (attempt - 1)));
                }
            }
        }
    }

    pub(crate) fn head(&self, repo: &str, revision: &str, file: &str) -> Result<Remote> {
        let url = format!("{}/{repo}/resolve/{revision}/{file}", self.endpoint);
        let response = self.send(|t| self.authorized(self.no_redirect.head(&url), t))?;
        self.check_status(&response, &format!("{repo}:{file}"), repo)?;
        let headers = response.headers();
        let text = |name: &str| {
            headers.get(name).and_then(|v| v.to_str().ok()).map(|v| v.trim_matches('"').to_owned())
        };
        let size = text("x-linked-size")
            .or_else(|| (!response.status().is_redirection()).then(|| text("content-length")).flatten())
            .and_then(|v| v.parse().ok());
        let sha256 = text("x-linked-etag")
            .filter(|v| v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(|v| v.to_ascii_lowercase());
        Ok(Remote { url, commit: text("x-repo-commit"), size, sha256 })
    }

    /// Downloads `remote` into `dir/file`, resuming a `.part` left by an
    /// earlier run. Returns the file's sha256.
    pub(crate) fn download(
        &self,
        remote: &Remote,
        dir: &Path,
        file: &str,
        expected_sha: Option<&str>,
        progress: &mut Progress,
    ) -> Result<String> {
        fs::create_dir_all(dir)?;
        let _lock = Lock::acquire(&dir.join(lock_name(file)), file)?;
        let part = dir.join(partial_name(file));
        let mut have = fs::metadata(&part).map_or(0, |m| m.len());
        if remote.size.is_some_and(|size| have > size) {
            fs::remove_file(&part)?;
            have = 0;
        }
        if let Some(size) = remote.size {
            check_space(dir, size - have)?;
        }
        let mut hasher = Sha256::new();
        if have > 0 {
            progress.message(&format!("Checking partial download ({})...", human_size(have)));
            hash_into(&part, &mut hasher)?;
        }
        progress.start(remote.size, have);
        let mut attempt = 0;
        loop {
            match self.fetch_into(remote, &part, &mut have, &mut hasher, progress) {
                Ok(()) => break,
                Err(Fetch::Fatal(error)) => return Err(error),
                Err(Fetch::Retry(error)) if attempt >= RETRIES => {
                    progress.abandon();
                    let total = remote.size.map_or(String::new(), |s| format!(" of {}", human_size(s)));
                    return Err(Error::Invalid(format!(
                        "download of {file} stopped at {}{total}: {error}\n  \
                         hint: run the same command again to resume from {}",
                        human_size(have),
                        human_size(have)
                    )));
                }
                Err(Fetch::Retry(error)) => {
                    attempt += 1;
                    let wait = Duration::from_secs(1 << (attempt - 1));
                    progress.suspend(|| {
                        crate::cli_ui::warn(&format!(
                            "{error} at {}, retrying ({attempt}/{RETRIES}) in {}s...",
                            human_size(have),
                            wait.as_secs()
                        ))
                    });
                    std::thread::sleep(wait);
                }
            }
        }
        progress.finish();
        let digest = hex(&hasher.finalize());
        let wanted = expected_sha.or(remote.sha256.as_deref());
        if let Some(wanted) = wanted.filter(|w| !w.eq_ignore_ascii_case(&digest)) {
            let _ = fs::remove_file(&part);
            return Err(fail(
                exit::CHECKSUM,
                format!(
                    "checksum mismatch for {file}; the download was deleted\n  \
                     expected sha256 {wanted}\n  \
                     got      sha256 {digest}\n  \
                     hint: run the same command again; if it fails again, report it at https://github.com/natanloterio/palito/issues"
                ),
            ));
        }
        // Windows flushes only handles opened for writing (FlushFileBuffers).
        OpenOptions::new().write(true).open(&part)?.sync_all()?;
        fs::rename(&part, dir.join(file))?;
        Ok(digest)
    }

    fn fetch_into(
        &self,
        remote: &Remote,
        part: &Path,
        have: &mut u64,
        hasher: &mut Sha256,
        progress: &mut Progress,
    ) -> std::result::Result<(), Fetch> {
        if remote.size.is_some_and(|size| *have == size) && part.exists() {
            return Ok(());
        }
        let start = *have;
        let use_hf_auth = host_of(&remote.url) == host_of(&self.endpoint);
        let response = if use_hf_auth {
            self.send(|t| {
                let request = self.authorized(self.client.get(&remote.url), t);
                if start > 0 {
                    request.header(header::RANGE, format!("bytes={start}-"))
                } else {
                    request
                }
            })
        } else {
            let request = self.client.get(&remote.url);
            let request = if start > 0 {
                request.header(header::RANGE, format!("bytes={start}-"))
            } else {
                request
            };
            request.send().map_err(|e| network_error(&e))
        }
        .map_err(Fetch::Retry)?;
        let status = response.status();
        if status.is_server_error() {
            return Err(Fetch::Retry(Error::Invalid(format!("HTTP {status}"))));
        }
        if !status.is_success() {
            return Err(Fetch::Fatal(Error::Invalid(format!(
                "{} answered HTTP {status} while downloading",
                host_of(&remote.url)
            ))));
        }
        let mut out = OpenOptions::new().create(true).append(true).open(part).map_err(io_fatal)?;
        if start > 0 && status != StatusCode::PARTIAL_CONTENT {
            // The server ignored Range: start over.
            out.set_len(0).map_err(io_fatal)?;
            *have = 0;
            *hasher = Sha256::new();
            progress.start(remote.size, 0);
        }
        let mut reader = response;
        let mut buffer = vec![0u8; CHUNK];
        loop {
            let read = match reader.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => n,
                Err(error) => return Err(Fetch::Retry(Error::Invalid(format!("connection lost ({error})")))),
            };
            out.write_all(&buffer[..read]).map_err(io_fatal)?;
            hasher.update(&buffer[..read]);
            *have += read as u64;
            progress.set(*have);
        }
        match remote.size {
            Some(size) if *have < size => Err(Fetch::Retry(Error::Invalid("connection closed early".into()))),
            _ => Ok(()),
        }
    }
}

enum Fetch {
    Retry(Error),
    Fatal(Error),
}

fn io_fatal(error: std::io::Error) -> Fetch {
    Fetch::Fatal(error.into())
}

fn hash_into(path: &Path, hasher: &mut Sha256) -> Result<()> {
    let mut file = File::open(path)?;
    let mut buffer = vec![0u8; CHUNK];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(());
        }
        hasher.update(&buffer[..read]);
    }
}

/// sha256 of a file on disk (`pull --verify`).
pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    hash_into(path, &mut hasher)?;
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Bytes needed on top of the download, as the free-space rule.
pub(crate) fn space_needed(remaining: u64) -> u64 {
    remaining + DISK_MARGIN
}

pub(super) fn check_space(dir: &Path, remaining: u64) -> Result<()> {
    let Ok(free) = fs4::available_space(dir) else { return Ok(()) };
    if free >= space_needed(remaining) {
        return Ok(());
    }
    Err(fail(
        exit::DISK_SPACE,
        format!(
            "not enough space in {}: {} needed, {} free\n  \
             hint: free up space, or download to another disk: PALITO_MODELS=/mnt/big/palito palito pull ...",
            dir.display(),
            human_size(remaining),
            human_size(free)
        ),
    ))
}

/// One download per file at a time; a lock left by a dead process is taken over.
pub(super) struct Lock(PathBuf);

impl Lock {
    pub(super) fn acquire(path: &Path, file: &str) -> Result<Self> {
        for _ in 0..2 {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(mut handle) => {
                    write!(handle, "{}", std::process::id())?;
                    return Ok(Self(path.to_owned()));
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    let pid = fs::read_to_string(path).ok().and_then(|p| p.trim().parse::<u32>().ok());
                    if pid.is_some_and(process_alive) {
                        return Err(Error::Invalid(format!(
                            "another palito (pid {}) is already downloading {file}\n  \
                             hint: wait for it to finish, or stop it and run this again",
                            pid.unwrap_or_default()
                        )));
                    }
                    fs::remove_file(path)?;
                }
                Err(error) => return Err(error.into()),
            }
        }
        Err(Error::Invalid(format!("could not lock {}", path.display())))
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(target_os = "linux")]
fn process_alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// Without /proc a lock is trusted; a stale one is removed by hand.
#[cfg(not(target_os = "linux"))]
fn process_alive(_pid: u32) -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosts_and_space_rule() {
        assert_eq!(host_of("https://huggingface.co/a/b"), "huggingface.co");
        assert_eq!(host_of("http://127.0.0.1:9/x"), "127.0.0.1:9");
        assert_eq!(space_needed(1 << 30), (1 << 30) + (512 << 20));
    }

    #[test]
    fn lock_is_exclusive_and_released() {
        let dir = super::super::store::tests::temp_dir("lock");
        let path = dir.join(".m.lock");
        let lock = Lock::acquire(&path, "m").unwrap();
        assert!(Lock::acquire(&path, "m").is_err());
        drop(lock);
        assert!(!path.exists());
        fs::write(&path, "999999999").unwrap(); // dead pid
        let _taken = Lock::acquire(&path, "m").unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn hashes_files() {
        let dir = super::super::store::tests::temp_dir("hash");
        let path = dir.join("f");
        fs::write(&path, b"abc").unwrap();
        assert_eq!(
            sha256_file(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
