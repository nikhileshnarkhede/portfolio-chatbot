# tinyasr, compiled

Speech recognition from [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr), Apache-2.0
(see LICENSE). The project publishes source only, so these are builds of commit
`c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, unmodified, for 64-bit Intel/AMD Linux (glibc 2.34 or newer) and Windows:

```bash
cargo rustc --release --features c-api --crate-type cdylib
cargo rustc --release --features c-api --crate-type cdylib --target x86_64-pc-windows-gnu
```

SHA-256:

```
9319dba7da7b35ca68aa98e6154f56d0c08ce2b6b63574650d5e90445de6cd06  libtinyasr.so
6a57854314510b636c283095715b504bc716f6136d94f6739d3e9c487418788f  tinyasr.dll
```

On any other system the chatbot works as before, without the microphone.
