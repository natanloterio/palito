# Palito Commercial & OEM License

Copyright (c) 2026 Natan Loterio. All rights reserved.

Palito is **dual-licensed**:

1. **Open Source (`AGPL-3.0-only`):** Available free of charge under the [GNU Affero General Public License v3.0 only](LICENSE).
2. **Commercial / OEM License:** Available under separate commercial terms from Natan Loterio for organizations that cannot comply with the copyleft and network source-disclosure obligations of `AGPL-3.0-only`.

## When `AGPL-3.0-only` is sufficient (free)

You do **not** need a commercial license if you:

- Use `palito` personally, for academic research, or for internal evaluation and benchmarking where no modified version is exposed to external users over a network and no closed-source binary is distributed.
- Build and distribute open-source applications or services whose complete corresponding source code is made available under `AGPL-3.0-only` in accordance with [LICENSE](LICENSE).

## When you need a Commercial / OEM License

You need a commercial license if you want to do any of the following **without** licensing your own application or service under `AGPL-3.0-only`:

- **In-process SDK / FFI embedding:** Link `libpalito` (`libpalito.so`, `palito.dll`, `libpalito.dylib`, `include/palito.h`) or any Palito language binding (C#, Java, Node.js, Python, Go, Rust, C) into a closed-source desktop, workstation, mobile, embedded, or server product distributed to customers or third parties.
- **OEM & appliance redistribution:** Bundle the `palito` runtime, `.palito` (`PLT1` / `PLT2`) conversion tooling, or native libraries inside a proprietary installer, hardware appliance, or on-premise customer package.
- **Modified network services:** Run a modified version of Palito behind a commercial network service, API, or SaaS without releasing your modifications under `AGPL-3.0-only` (Section 13).
- **Enterprise assurances:** Receive signed LTS builds, commercial support SLAs, prioritized hardware/model enablement, or contractual indemnification.

## Obtaining a Commercial License or Design Partner Slot

For OEM licensing, embedded private-AI integration sprints, or Design Partner inquiries, open an issue or reach out via [github.com/natanloterio/palito](https://github.com/natanloterio/palito).

## Contributions

By submitting a pull request, patch, or other contribution to this repository, you certify that you have the right to submit it and agree that your contribution is licensed under `AGPL-3.0-only` **and** grant Natan Loterio a perpetual, worldwide, irrevocable, royalty-free right to distribute, sublicense, and relicense the contribution as part of commercially licensed editions of Palito.

## Historical Releases

Commits and tagged releases up to and including `v0.20.0` were published under the MIT License; copies of those historical versions remain governed by the license distributed with them. All commits after `v0.20.0` (`v0.21.0` onward) are governed by this dual-license model (`AGPL-3.0-only` or a Palito Commercial License).
