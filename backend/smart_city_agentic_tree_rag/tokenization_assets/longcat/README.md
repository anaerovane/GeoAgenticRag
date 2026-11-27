# LongCat tokenizer asset

- Source: `meituan-longcat/LongCat-2.0`
- Revision: `834bf5ffe3047aa9f6cc7a64a9bc068b146b8274`
- File: `tokenizer.json`
- SHA-256: `7b1163a456094f3c86c1a32f7b4153d603c589f4c05c3aedbb4d8ad8e0419e7d`
- License: MIT (upstream model card)

QTroute uses this local tokenizer to estimate serialized LongCat request token counts before sending. The hosted LongCat API documents token usage in responses but does not expose a tokenizer endpoint. These local preflight counts therefore estimate the API's token accounting; response `usage.prompt_tokens` is authoritative.
