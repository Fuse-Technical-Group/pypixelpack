# pypixelpack — Specification

Solution-space document. Requirements live in
[REQUIREMENTS.md](REQUIREMENTS.md); remaining work in
[ROADMAP.md](ROADMAP.md). A slug in backticks resolves in the named
repository, not here.

## Problem §spec:problem

*Status: complete*

A frame's RGB and the bytes it becomes on a wire are separated by two
steps: an encoding (colour matrix, range, chroma subsampling) and a
layout (how samples sit in words). Both are pure arithmetic, and both
existed inside device tools — the layout twice, once per array backend,
and the encoding once, bound to one matrix (§req:problem-statement).
This library holds each once, written against a caller-supplied array
namespace, so a host binding and a GPU pipeline share one source and a
measurement session declares an encoding it never implements.

## Package shape §spec:package-shape

*Status: complete*

The distribution is `pypixelpack` on PyPI; the import package is
`pypixelpack`. numpy is the only dependency and the reference backend;
importing the package pulls no other array library
(§req:quality-attributes footprint). The package runs on CPython 3.12+
on macOS, Linux and Windows, and opens no device and no socket
(§req:constraints).

**Why one package and no extras.** Layouts and encodings are a few
hundred lines with one dependency between them; an extra would price a
seam nobody pays for.

## Backend §spec:backend

*Status: complete*

Every function takes an `xp` keyword — the array namespace — defaulting
to numpy, and operates on arrays that namespace produced. torch arrays
stay on their device throughout: no function calls `.cpu()`, and the
output is allocated on the input's device. The namespace contract is
the one display-patterns records (`§spec:render-model` there), and
`pypixelpack/_backend.py` lists what this library draws on it. Every
integer intermediate is int64, the widest type both backends shift
without sign, so the bytes agree; the only read of array values, the
range check on `pack`, runs eager and is skipped under a compiler.

**Why a namespace parameter and not a backend registry.** The caller
already knows its backend; a parameter is the whole mechanism. **Why
torch is never a dependency.** The host consumers never import it, and
the device consumer already has it.

**Why words become bytes by memory view.** A 32-bit word is
serialised by reinterpreting its memory, not by shifting four times, so
the library assumes a little-endian host and refuses to import on any
other: every target this organization runs is little-endian, and a
silent byte-swap would be worse than a loud refusal.

**Why fusion is a contract, not a hope.** The device consumer wraps
these functions in `torch.compile`; a rewrite that introduced Python
control flow on array values, or a numpy call on a torch tensor, would
still return correct bytes and silently run eager. The library
therefore asserts, in its own tests, that the torch path compiles and
that its bytes match the eager and numpy paths
(§req:quality-attributes fusion).

## Layouts §spec:layouts

*Status: complete*

A layout names how integer component samples sit in a byte buffer:
its pixel group, bytes per group, and bit depth. `pack(pixels, layout,
row_bytes)` takes `(H, W, channels)` integer samples and returns a 1-D
byte buffer of `H × row_bytes`; `unpack` is its inverse, and `unpack ∘
pack` is identity for every layout. Layouts are keyed by plain string,
and the table is public. `channels(layout)` is 3, or 4 for a layout in
`ALPHA_LAYOUTS`.

The catalog is what pydecklink held (`§spec:pixel-packing` there) plus
the SDK formats nothing packed: `argb`, `bgra`, `r210`, `r10b`, `r10l`,
`v210`, `2vuy`, `r12b`, `r12l`, `ay10`. RGB layouts carry `[R, G, B]`;
`v210` and `2vuy` carry `[Y, Cb, Cr]` with chroma sampled from even
columns on pack and replicated on unpack, so identity holds when chroma
agrees within each horizontal pair — inherent to 4:2:2, not a packing
loss. `ay10` carries `[Y, Cb, Cr, A]`: 4:2:2 chroma as `v210`, and a
per-pixel alpha at the layout's depth, full range. Byte layouts are the
format's own reference, and this document does not restate them.

Provenance, settled against FFmpeg, CoreVideo `CVPixelBuffer.h` and
the DeckLink SDK 15.3 (`DeckLinkAPIModes.h`, manual section 3.4):

| layout | standing | outside the SDK |
| --- | --- | --- |
| `argb`, `bgra` | standard | FFmpeg `AV_PIX_FMT_ARGB` / `BGRA`; CoreVideo `32ARGB` / `32BGRA` |
| `v210` | standard | FFmpeg codec `v210`; CoreVideo `422YpCbCr10` |
| `2vuy` | standard | FFmpeg `AV_PIX_FMT_UYVY422`, tag `'2vuy'`; CoreVideo `422YpCbCr8` |
| `r210` | standard | FFmpeg codec `r210`, tag `'r210'`; `AV_PIX_FMT_X2RGB10BE` |
| `r10b` | SDK spelling of a standard word | byte-identical to FFmpeg codec `r10k` and CoreVideo `30RGB` `'R10k'` |
| `r10l` | SDK spelling | the `r10b` word little-endian; FFmpeg reads it only as `'R10k'` with `DpxE` extradata |
| `r12b`, `r12l` | SDK only | no FFmpeg pixel format, codec or tag; FFmpeg's and GStreamer's DeckLink inputs refuse both |
| `ay10` | SDK only | `bmdFormat10BitYUVA`, tag `'Ay10'`; no FFmpeg pixel format or codec. The `r210` word shape with `(A, Cb, Y)` for `(R, G, B)`; manual section 3.4 (15.3 p.254, 16.0 p.262) is the sole reference |

**Why every layout moves and not v210 alone.** `r210` is uncompressed
10-bit RGB 4:4:4 and is what an RGB 4:4:4 SDI feed needs; hoisting one
layout reopens the question on the next. **Why string keys.** The only
vendor-specific fact in the source module was the map from an SDK enum
to a name; that map stays with the vendor binding, and this library
never sees the enum. **Why `r10b` is not spelled `r10k`.** The key is
the name a DeckLink consumer holds; the identity above tells an FFmpeg
caller which layout reads its bytes. **Why alpha is a fourth channel
and not a second array.** A keyed output is one frame whose alpha
rides beside its colour in the same words; one `(H, W, 4)` array keeps
that pairing in the caller's hands from encode to DMA, where a separate
alpha argument would let the two drift in shape or device. The 8-bit
ARGB and BGRA layouts keep writing alpha at peak: nothing drives them
keyed, and a channel count that changed by layout would break every
caller holding a three-channel frame.

## Encoding §spec:encoding

*Status: complete*

An encoding maps RGB in [0, 1] to integer component samples and back: a
colour matrix (`bt601`, `bt709`, `bt2020`), a level range (`narrow`,
`full`, `fullprotect`), a chroma subsampling (`444`, `422` or `420`) with a
chroma siting, and a bit depth
from 8 to 16 — or a layout name, which selects the depth and subsampling
that wire format carries and refuses a keyword that contradicts them.
Without a layout, the depth defaults to 10 bits and the subsampling has no
default: `encode` and `decode` shall refuse a call that names neither a
layout nor a subsampling.
`encode` and `decode` are each other's inverse to within half a code per
component, round half to even in float32 on every backend so host and
device agree, and take the same `xp` as the layouts. `legal_codes`
returns the spans a level range represents at a depth. An encoding
covers the colour samples only: a layout in `ALPHA_LAYOUTS` names its
depth and subsampling the same way, and the caller supplies alpha as a
full-range code at that depth in the fourth channel.

`encode_rgb` and `decode_rgb` map the same float RGB to `[R, G, B]`
codes at a level range and depth, with no matrix and no subsampling.
Every component takes the luma span: narrow range quantises R, G and B
as Y, `(219 E + 16) × 2^(n−8)` (ITU-R BT.709-6 item 3.4, BT.2100-3
Table 9), so 10-bit narrow RGB runs 64..940 and full range every code.
The rounding, the float32 arithmetic and the clamp are `encode`'s, and
`encode_rgb ∘ decode_rgb` is identity on every legal code.

`422` halves chroma along each row and `420` halves it along each row and
then down each column. The siting places each chroma sample. `cosited`, the
default, puts it on the even luma sample (and the even line, for `420`), as
SMPTE ST 2036-1:2014 section 7.7 and ITU-R BT.709-6 site it. Encode filters
by `[1 2 1] / 4` about that sample, computed as `(left + right) × 0.25 +
centre × 0.5`, and decode interpolates each sample between two as their
mean. `chroma_filter` names the co-sited encode filter: `"121"`, the
default, is that filter, and `"none"` keeps the co-sited siting and drops
it, so each pair takes its even sample's chroma, and each 4:2:0 block its
even sample on its even line. A name leaves room for a longer filter
without a second parameter. A synthetic frame that holds one
colour over each chroma block, such as a pattern that identifies the
links of a two-sample-interleave division, then keeps its 4:4:4 chroma
exactly, where the filter would leak a quarter of each neighbouring
block into it. Decode is unchanged, because the siting is. Centred
chroma is a pair mean by definition, so any `chroma_filter` with
`centred` is refused. `centred` puts the sample between the pixels it covers: encode
averages each pair, along the row before down the column, and decode
repeats each sample over its pixels. Off either end, both read the edge
sample again, so an odd trailing column or row filters as its own pair. A
subsampled array keeps the full `(H, W, 3)` shape, each chroma sample
written to every pixel it covers; decode reads the sample from the pair's
first pixel.

`fullprotect` is ST 2110-20:2022 section 7.3's `RANGE=FULLPROTECT`,
which that section defines as the permitted range of SMPTE RP 2077:2013
section 5. RP 2077 equation (1) clamps a full-range code into
`[CV_LOW, CV_HIGH]` and equation (2) carries a permitted code back
unchanged, so `fullprotect` keeps full range's black, white, chroma
midpoint and scale, and excludes the protected codes by clamping alone.
Decode is full range's. RP 2077 leaves `CV_LOW` and `CV_HIGH` to the
interface; this library takes the timing-reference codes of BT.709-6
item 4.7 and BT.2100-3 Table 9, the codes whose top eight bits are all
zero or all one: `[2^(n−8), 2^n − 2^(n−8) − 1]`, so 1..254 at 8 bits,
4..1019 at 10 and 16..4079 at 12. Every component, chroma included,
clamps to that span. `fullprotect` at any other depth shall be refused. ST 2110-20 permits `FULLPROTECT`
only outside BT.2100 colorimetry; the library leaves that signalling
rule to the transport.

RGB outside [0, 1] clamps to the span's ends on encode, and decode clamps
its output to [0, 1]: sub-black and super-white codes are representable
on the wire but are not carried through this library's float RGB, which
is a display-referred convention, not a scene-referred one.

Seeded verbatim from a GPU render pipeline's BT.709 narrow-range
conversion, which serves its SDI and ST 2110 outputs from one matrix so
the coefficients cannot drift between them;
a 10-bit narrow-range 4:2:2 encode with `siting="centred"`, packed to
v210 here, reproduces its bytes exactly.

**Why RGB codes share the luma span.** An RGB wire format at narrow
range carries R, G and B on luma's black and white; a separate span
would let RGB and YCbCr disagree on what black is. **Why FULLPROTECT
is a clamp and not a rescale.** RP 2077 section 5 maps full range onto
a protected interface without scaling, so a full-range source keeps
every code it can carry; rescaling onto the permitted span was rejected
because it would move every code and match no sender that implements
the RP. **Why the protected span follows the top eight bits.** BT.709-6
and BT.2100-3 state it at 8, 10 and 12 bits. **Why other depths are
refused.** No standard states protected codes at 16 bits, since no SDI
mapping carries 16-bit samples, and neither ST 2110-20 nor RP 2077 fixes
them per depth. Extending the top-eight-bits rule to 16 bits was rejected:
a span no source is known to use would clamp a real source's picture
without warning, where a refusal names the gap.
**Why the matrix is a parameter.** v210 is a container; the colorimetry
is signalled beside it, BT.709 for HD and BT.2020 for UHD. A constant
serves one deployment and forks for the next. **Why narrow range is
explicit.** Narrow range cannot represent every RGB code — 10-bit
luma has 877 levels — so a caller driving exact code values needs to
know which ones survive; the library exposes the representable set
rather than rounding silently. **Why encoding lives with layout.** A
measurement session defines a patch as what the processor receives and
declares the encoding between that and the wire; the declaration is only
meaningful if one implementation answers to it. **Why co-sited is the default.** The production
standards site subsampled chroma on even samples, and a receiver that
follows them shifts centred chroma half a pixel; the default is the one a
conforming receiver reads correctly. A plain even-sample pick was rejected
because it aliases, and the `[1 2 1]` filter costs one more tap. `centred`
stays for an output whose receiver expects it and for byte-identity with
pictures already encoded that way. **Why 4:2:2 keeps the
full shape.** A 4:2:2 encode returns `(H, W, 3)` with chroma equal
within each horizontal pair — what `pack` reads for a layout in
`SUBSAMPLED_422` — rather than a half-width chroma plane, so one array
convention runs from `encode` through `pack` and back. **Why a layout
names its encoding.** `encode(rgb)` at defaults packed to v210 would
silently drop odd-column chroma, and an 8-bit encode would land narrow
levels in a 10-bit container as valid bytes and a wrong picture; the
`ENCODINGS` table makes the wire's expectation the thing a caller names.
**Why the subsampling has no default.** A subsampled array keeps the full
shape, so codes `unpack` returned for a 4:2:2 layout decode as `444`
without complaint: each chroma sample is repeated over its pair rather
than placed by its siting, a wrong picture and no error. A `444` default
was rejected for that reason, and so was guessing the subsampling from
the array, which equal neighbouring chroma does not settle. The depth
keeps its default, because a wrong depth moves every code and shows at
once.

## Consumers §spec:consumers

*Status: complete*

pydecklink imports the layouts and keeps the map from its `PixelFormat`
enum to a layout name; its `pack`/`unpack` surface is unchanged and
importing `pydecklink` still pulls no packing code. A GPU render
pipeline imports layouts and encoding on torch, on the device, and
deletes its copies. display-measure declares an encoding by name and matrix through
bmd-signal-gen and pydecklink and carries no conversion.

**Why adoption is behind one release each.** Extraction is verbatim
first, so a consumer's before-and-after is byte-comparable; reshaping
happens here afterward, against consumers that already pass.

## Scope boundaries §spec:non-goals

*Status: complete*

Not this library: transport (what a buffer is for — a DeckLink frame,
an RTP payload — belongs to pydecklink and pyst2110); device access;
resizing or resampling; colour management beyond the stated matrix and
range; image content (display-patterns); the ST 2110-20 pgroup until a
second consumer exists for it.
