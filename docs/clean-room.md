# Third-party code policy

flashrt is Apache-2.0. Everything in this repository must be either written here or
vendored from a project whose license allows it, with that license kept alongside.

## History: the clean-room rule for Strata (2026-09 to 2026-12-13)

Until 2026-12-13 flashrt was a clean room with respect to
[Strata](https://github.com/Niko1221/Strata): Strata had no license file when flashrt started
(2026-09), so its code was treated as all rights reserved. flashrt used its ideas (README,
`docs/DETAILS.md`, the paper, our own measurements) and never opened its `src/` or `tools/`.

Strata has carried the MIT license since 2026-09-28 (its commit "License: MIT"; the ggml code, the
font and the projection vector keep their own licenses). This was noticed on 2026-12-13, and the
owner dropped the clean-room rule the same day. Code written before then was written without
reading Strata's source.

## Allowed sources

| Source | License | May we copy code? |
|---|---|---|
| ggml / llama.cpp | MIT | Yes: keep the MIT notice in the vendored directory |
| ik_llama.cpp | MIT | Yes, same |
| Strata (github.com/Niko1221/Strata) | MIT (since 2026-09-28) | Yes, same; except the parts its LICENSE excludes (its ggml code keeps ggml's MIT notice; the font and the projection vector keep their own licenses) |
| Basalt (github.com/jesdga95/basalt, a Strata fork) | MIT | Yes, same; its `THIRD_PARTY_LICENSES` lists what it carries from others |
| CUTLASS | BSD-3-Clause | Yes, same |
| vLLM, SGLang | Apache-2.0 | Yes: keep their NOTICE entries and mark modified files |
| Papers, blog posts, public benchmarks | n/a | Ideas and algorithms only; cite them |

Check a project's LICENSE at the commit you copy from, and record that commit in the copied file's
header. Reviews still ask for the origin of any non-trivial kernel or algorithm (a paper, our
derivation, or a vendored or adapted permissive file).

## Copied or modified third-party files

MIT and BSD: keep the copyright and license notice with the copied code (in the file's header, or in
the vendored directory's LICENSE), and list the project in `NOTICE`.

Apache-2.0 section 4(b): modified files carry a prominent notice that they were changed.

For any of them, use a header line such as:

```
// Adapted for flashrt (2026-xx-xx) from <project> <commit>, <path>, <license>: <what changed>.
```
