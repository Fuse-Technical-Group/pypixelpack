# pypixelpack

pypixelpack converts video frames between the RGB a program works in and
the bytes that video hardware sends and receives. It owns two steps of
that conversion, and it never touches a device itself.

The first step is the encoding. Video interfaces rarely carry RGB
directly. Most carry Y′CbCr: a luma code and two color-difference codes
per pixel, computed with a color matrix, limited to a level range, and
often sharing chroma between neighboring pixels. pypixelpack turns float
RGB into those integer codes and back.

The second step is the layout, which decides how the codes sit in memory.
A layout packs a group of pixels into a fixed number of bytes. For
example, v210 fits six 10-bit pixels into 16 bytes. pypixelpack packs code
arrays into a layout's bytes and unpacks them again.

Both steps are written once against an array namespace that the caller
supplies. numpy is the default, for a frame in host memory. Passing torch
runs the same code on a frame that never leaves the GPU, so a render
pipeline can encode and pack its output where it was drawn.

## Installation

pypixelpack needs Python 3.12 or later on a little-endian
host. Add it to a project from PyPI:

```sh
uv add pypixelpack
```

numpy is the only dependency. To use the GPU path, install torch
yourself; pypixelpack never depends on it.

## Usage

This example encodes a 1080p frame as 10-bit 4:2:2 Y′CbCr, packs it as
v210, and reverses both steps:

```python
import numpy as np
from pypixelpack import decode, encode, pack, unpack

rgb = np.zeros((1080, 1920, 3), dtype=np.float32)  # [R, G, B] in [0, 1]
codes = encode(rgb, subsampling="422")  # (H, W, 3) uint16 [Y, Cb, Cr]
data = pack(codes, "v210", row_bytes=5120)  # 1-D uint8, DMA-ready
back = unpack(data, "v210", width=1920, height=1080, row_bytes=5120)
rgb_again = decode(back, subsampling="422")  # float32 [R, G, B] in [0, 1]
```

`row_bytes` is the length of one line in the buffer, including any
padding the hardware asks for. `row_bytes("v210", 1920)` gives the
smallest value that holds the line, which is 5120 here.

On a GPU host, pass the namespace as `xp`, and the arrays stay on the
device:

```python
import torch

codes = encode(rgb_on_cuda, subsampling="422", xp=torch)
data = pack(codes, "v210", row_bytes=5120, xp=torch)
```

## Layouts

The layouts follow the pixel formats in section 3.4 of the Blackmagic
DeckLink SDK manual, and take their names.
`LAYOUTS` maps each name to its pixels per group, bytes per group, and
bit depth:

| Layout | Carries | Group |
| --- | --- | --- |
| `argb`, `bgra` | 8-bit RGB | 1 pixel in 4 bytes |
| `r210`, `r10b`, `r10l` | 10-bit RGB | 1 pixel in 4 bytes |
| `r12b`, `r12l` | 12-bit RGB | 8 pixels in 36 bytes |
| `2vuy` | 8-bit Y′CbCr 4:2:2 | 2 pixels in 4 bytes |
| `v210` | 10-bit Y′CbCr 4:2:2 | 6 pixels in 16 bytes |
| `ay10` | 10-bit Y′CbCr 4:2:2 with alpha | 64 pixels in 256 bytes |

RGB layouts take pixels as `[R, G, B]`. `argb` and `bgra` write their
alpha byte at peak on `pack` and drop it on `unpack`. `v210` and `2vuy`
take `[Y, Cb, Cr]`. They read chroma from the even columns on `pack`, and
`unpack` copies it across each pair of pixels. `ay10` takes
`[Y, Cb, Cr, A]`, with an alpha value for every pixel.

### Layout functions

- `pack(pixels, layout, row_bytes, *, xp=numpy)` packs `(H, W, channels)`
  integer samples into a 1-D `uint8` buffer of `H × row_bytes` bytes, on
  the input's device.
- `unpack(data, layout, width, height, row_bytes, *, xp=numpy)` is the inverse. `unpack(pack(x))` returns `x` for every layout, provided
  a 4:2:2 layout's input has equal chroma within each pair, as `encode`
  writes it. It returns `uint8` for 8-bit layouts and `uint16` for the
  others.
- `row_bytes(layout, width)` returns the smallest `row_bytes` that holds
  a line.
- `channels(layout)` returns 4 for a layout in `ALPHA_LAYOUTS`, and 3 for
  any other.

`pack` raises `ValueError` for an unknown layout, for a `row_bytes`
shorter than the packed line, and for a sample outside the layout's bit
depth. It skips that last check under `torch.compile`, because a compiler
cannot trace it and a compiled caller trusts its own inputs.

## Encodings

An encoding has four parts:

- A **matrix** weights R, G, and B into
  luma. `MATRICES` maps `bt601`,
  `bt709` and `bt2020` to their `(KR, KB)` coefficients.
- A **level range** sets which codes are in use. `narrow` puts luma at
  16–235 and chroma at 16–240 at 8 bits, scaled up for deeper samples.
  `full` uses every code. `fullprotect` is full range without the codes
  that an SDI-derived interface reserves for timing, such as 4–1019 at
  10 bits. It is defined at 8, 10, and 12 bits only.
- A **subsampling** says how many pixels share a chroma sample. `444`
  gives every pixel its own, `422` halves chroma along each row, and
  `420` halves it along each row and column.
- A **siting** says where a shared chroma sample sits. `cosited`, the
  default, places it on the even samples and lines, as SMPTE ST 2036-1
  and BT.709 do, and filters it with `[1 2 1] / 4`. `centred` places it
  between each pair and averages the pair.
- A **chroma filter** says how co-sited chroma is computed. `"121"`, the
  default, filters it with `[1 2 1] / 4`, which suits camera and rendered
  pictures. `"none"` carries each even sample's own chroma, which a
  synthetic test pattern needs when it holds one colour over each chroma
  block, because the filter mixes each block with its neighbour. The
  siting is the same either way, so a receiver decodes both alike.
  Centred chroma is a pair mean and takes no filter.

A layout implies a depth and subsampling. `encoding_for(layout)` returns
that `(bits, subsampling)` pair, from the `ENCODINGS` table: `v210` and
`ay10` are 10-bit 4:2:2, and `2vuy` is 8-bit 4:2:2.

Both directions compute in float32 on every backend, and encoding rounds
half to even, so numpy and torch produce the same codes. Encoded codes
clamp to the level range.

### Encoding functions

- `encode(rgb, *, matrix="bt709", levels="narrow", layout=None,
  bits=None, subsampling=None, siting="cosited", chroma_filter=None,
  xp=numpy)` maps
  `(H, W, 3)` float RGB in `[0, 1]` to `(H, W, 3)` `uint16`
  `[Y, Cb, Cr]`. Passing `layout` selects the depth and subsampling that
  layout carries, and a `bits` or `subsampling` that contradicts it is
  refused. Without a layout, `subsampling` is required and `bits` defaults
  to 10. A subsampled
  result writes each chroma sample to every pixel it covers, which is
  the shape `pack` reads. `chroma_filter` names the co-sited filter,
  `"121"` unless set, or `"none"`; it is refused with centred siting.
- `decode(ycbcr, *, matrix="bt709", levels="narrow", layout=None,
  bits=None, subsampling=None, siting="cosited", xp=numpy)` is the
  inverse, to within half a code per component. It returns `float32` RGB
  clamped to `[0, 1]`. It interpolates co-sited chroma between samples
  and repeats centred chroma over its pixels.
- `encode_rgb(rgb, *, levels="narrow", bits=10, xp=numpy)` maps float RGB
  to `uint16` `[R, G, B]` codes with no matrix. Every component uses the
  luma span, such as 64–940 for 10-bit narrow range.
- `decode_rgb(codes, *, levels="narrow", bits=10, xp=numpy)` is its
  inverse, to within half a code per component. `encode_rgb(decode_rgb(c))`
  returns `c` for every legal code.
- `legal_codes(*, levels="narrow", bits=10)` returns the luma and chroma
  spans as `range` objects, with the chroma code that carries no color
  difference as `chroma_mid`. Narrow range can't represent every code, so
  `len(legal_codes().luma)` is 877.

`encode` and `decode` raise `ValueError` when a call names neither a
layout nor a subsampling, because 4:2:2 codes decoded as 4:4:4 give a
wrong picture with no error. They also raise it for an unknown matrix,
level range, subsampling, or siting, for `bits` outside
8–16, for `fullprotect` at any depth but 8, 10, or 12, and for a layout
that carries no component encoding. `encode_rgb` and `decode_rgb` raise
it for an unknown level range and for `bits` outside 8–16.

## Development

The design lives in [REQUIREMENTS.md](REQUIREMENTS.md),
[SPEC.md](SPEC.md) and [ROADMAP.md](ROADMAP.md).

To run the checks CI runs, at CI's tool versions, use `bfh-check`:

```bash
uvx --from "git+https://github.com/repentsinner/bug-free-happiness@v0.10.0#subdirectory=.github/tools/python" bfh-check
```

It runs `uv sync --locked`, ruff's lint and format checks, pyright, and
pytest. Its release is the one that `.github/workflows/quality.yml` pins.

`uv sync` installs the CPU build of torch into the dev group, so the
suite that compares numpy and torch can run. Without torch, those tests
skip. To confirm that the wheel works on numpy alone:

```sh
uv build
uv run --isolated --no-project --with dist/*.whl python tools/check_core_install.py
```

`tests/test_properties.py` checks the layouts and encodings on frames
that Hypothesis generates, and it shrinks a failure to the smallest frame
that shows it. CI draws 100 examples for each property. For a longer
search before a release or after a codec change, which draws 10,000,
run:

```sh
HYPOTHESIS_PROFILE=thorough uv run pytest tests/test_properties.py
```

## License

BSD-3-Clause. See [LICENSE](LICENSE).
