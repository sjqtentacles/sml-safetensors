(* float.sig -- IEEE-754 <-> bytes codec in pure Standard ML.

   Decodes and encodes IEEE-754 floating-point values to/from a
   `Word8Vector.vector` of raw bytes, for reading model weights and binary
   formats (safetensors, GGUF/npy, CBOR/msgpack floats, ...).

   Four widths: `f16` (half), `bf16` (bfloat16, the top 16 bits of an f32),
   `f32` (single), `f64` (double). Two byte orders: little-endian (`*Le`, the
   default for safetensors/x86) and big-endian (`*Be`, CBOR/network order).

   Decoding is exact and uses only integer arithmetic + `Math.pow`, so it is
   byte-identical under MLton and Poly/ML. Subnormals, signed zero, +/-inf and
   NaN are all handled. `decode*` raises `Subscript` if the bytes are not
   present at the given offset.

   Encoding rounds an SML `real` (an IEEE double) to the target width toward
   nearest, ties to even. The `f16`, `bf16` and `f32` encoders give +/-inf for
   a value that rounds beyond the largest finite one of the width. Every NaN
   decodes to one NaN value (payloads are dropped) and every NaN is encoded as
   the positive quiet NaN (7E00, 7FC0, 7FC00000, 7FF8000000000000).
   `encode* (decode* (bytes)) = bytes` for every finite,
   representable value (round-trip); `decode* (encode* x)` reproduces `x` up to
   the target width's precision. *)

signature FLOAT =
sig
  (* ---- decode: (bytes, offset) -> real ---- *)
  (* little-endian *)
  val decodeF16Le  : Word8Vector.vector * int -> real   (* 2 bytes *)
  val decodeBf16Le : Word8Vector.vector * int -> real   (* 2 bytes *)
  val decodeF32Le  : Word8Vector.vector * int -> real   (* 4 bytes *)
  val decodeF64Le  : Word8Vector.vector * int -> real   (* 8 bytes *)
  (* big-endian *)
  val decodeF16Be  : Word8Vector.vector * int -> real
  val decodeBf16Be : Word8Vector.vector * int -> real
  val decodeF32Be  : Word8Vector.vector * int -> real
  val decodeF64Be  : Word8Vector.vector * int -> real

  (* ---- encode: real -> fresh Word8Vector ---- *)
  val encodeF16Le  : real -> Word8Vector.vector
  val encodeBf16Le : real -> Word8Vector.vector
  val encodeF32Le  : real -> Word8Vector.vector
  val encodeF64Le  : real -> Word8Vector.vector
  val encodeF16Be  : real -> Word8Vector.vector
  val encodeBf16Be : real -> Word8Vector.vector
  val encodeF32Be  : real -> Word8Vector.vector
  val encodeF64Be  : real -> Word8Vector.vector

  (* ================================================================
     Format and byte order as values.

     The functions below are a second, faster implementation (no
     `Math.pow`, no `IntInf`) and return the same reals and bytes as the
     sixteen fixed names above; the test suite checks that on every
     16-bit pattern and on seeded 32- and 64-bit patterns. They differ in
     two documented ways. A bad offset always raises `Subscript` (or gives
     `NONE`), also when `offset + size` would overflow `int`. And the one
     double just below half the smallest subnormal of a narrow format
     encodes as zero on every compiler, where the fixed-name encoders give
     the smallest subnormal under Poly/ML 5.9.2 (its
     `Real.toLargeInt IEEEReal.TO_NEAREST (0.5 - 2^-54)` is 1).

     Functions taking `format * endian` are staged: apply them to the
     pair once and reuse the result in a loop.
     ================================================================ *)

  datatype format = F16 | BF16 | F32 | F64
  datatype endian = LE | BE

  val byteSize   : format -> int      (* 2, 2, 4, 8 *)
  val formatName : format -> string   (* "f16", "bf16", "f32", "f64" *)

  (* ---- scalar ---- *)
  (* `decode` raises `Subscript` unless `byteSize` bytes are present at the
     offset; `decodeOpt` returns NONE there and raises nothing. *)
  val decode    : format * endian -> Word8Vector.vector * int -> real
  val decodeOpt : format * endian -> Word8Vector.vector * int -> real option
  val decodeArr : format * endian -> Word8Array.array * int -> real
  val encode    : format * endian -> real -> Word8Vector.vector
  (* Writes `byteSize` bytes at the offset; raises `Subscript`, before
     writing anything, if they do not fit. *)
  val encodeInto : format * endian -> Word8Array.array * int * real -> unit

  (* ---- bulk ---- *)
  (* `decodeMany` raises `Size` unless the slice length is a multiple of
     `byteSize`. The result has one element per encoded value. *)
  val decodeMany : format * endian -> Word8VectorSlice.slice -> real vector
  (* `decodeInto (slice, dst, di)` stores the values at dst[di], dst[di+1],
     ...; raises `Size` as above and `Subscript` if they do not fit, in
     both cases before storing anything. *)
  val decodeInto : format * endian -> Word8VectorSlice.slice * real array * int -> unit
  (* Raises `Size` if the result would exceed `Word8Vector.maxLen`. *)
  val encodeMany : format * endian -> real vector -> Word8Vector.vector
  (* `encodeManyInto (dst, i, values)` writes the values back to back from
     byte i; raises `Subscript`, before writing anything, if they do not
     fit. *)
  val encodeManyInto : format * endian -> Word8Array.array * int * real vector -> unit

  (* ---- bit patterns ---- *)
  (* The IEEE bit pattern of the value rounded to the format, in the low
     bits of the word. Every NaN gives the positive quiet NaN. binary64 is
     returned and taken as (high word, low word). *)
  val toBits16   : real -> Word32.word
  val toBitsBf16 : real -> Word32.word
  val toBits32   : real -> Word32.word
  val toBits64   : real -> Word32.word * Word32.word
  (* `fromBits16` and `fromBitsBf16` ignore the high 16 bits. Every NaN
     pattern gives the same NaN (payloads are not kept). *)
  val fromBits16   : Word32.word -> real
  val fromBitsBf16 : Word32.word -> real
  val fromBits32   : Word32.word -> real
  val fromBits64   : Word32.word * Word32.word -> real

  (* ---- precision ---- *)
  (* The value of the format nearest to the argument, ties to even; beyond
     the format's range the result is an infinity. Same as decoding the
     encoding. `roundTo F64` is the identity. *)
  val roundTo : format -> real -> real
  (* True when `roundTo` changes nothing: the value survives a round trip
     through the format. True for NaN, infinities and both zeros. *)
  val fits : format -> real -> bool
  (* The shortest of F16, F32, F64 that `fits` (never BF16): the choice of
     RFC 8949 section 4.2.2, preferred serialization. *)
  val shortestFormat : real -> format

  val maxFinite    : format -> real
  val minNormal    : format -> real
  val minSubnormal : format -> real

  (* `nextUp fmt x` is the least value of the format greater than x, and
     `nextDown` the greatest one less than x (IEEE 754 nextUp/nextDown; x
     need not be a value of the format). nextUp of the largest finite value
     is +inf, of +inf is +inf, of -inf is the most negative finite value,
     of either zero is the smallest subnormal, and of the negative smallest
     subnormal is -0.0. NaN gives NaN. *)
  val nextUp   : format -> real -> real
  val nextDown : format -> real -> real
  (* The gap between neighbouring values of the format in the binade that
     holds |x|: 2^(e - mantissaBits) with e the exponent of |x| clamped to
     the format's normal range. So `ulp fmt 0.0 = minSubnormal fmt`. +inf
     for an infinity, NaN for NaN. *)
  val ulp : format -> real -> real
end
