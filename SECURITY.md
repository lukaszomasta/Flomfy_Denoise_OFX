# Security

## Getting the plugin

Download releases only from this repository's **Releases** page. Each release has a `SHA256SUMS.txt`; check the
zip against it before installing (see the release notes). Each release is built from the tagged commit, every
platform checked against the reference outputs in `tests/data`, and cannot be changed once published.

The binaries are not code-signed (Windows) or notarized (macOS). macOS marks a downloaded bundle as quarantined:
after checking the checksum, clear it with `sudo xattr -dr com.apple.quarantine FlomfyDenoise.ofx.bundle`.

## What the plugin does

It reads the frames the host hands it and writes the denoised frame back. It opens no network connections,
starts no programs and writes no files, except a timing log when `FLOMFY_DENOISE_TIMING` names one.

## Reporting a vulnerability

Please report security problems privately: open a draft security advisory on this repository
(Security > Advisories > Report a vulnerability), not a public issue.
