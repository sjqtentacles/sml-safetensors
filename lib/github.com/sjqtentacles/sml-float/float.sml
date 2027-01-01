(* float.sml -- IEEE-754 <-> bytes codec.

   Decoding uses only integer arithmetic + Math.pow on the sign/exponent/
   mantissa fields (the sml-cbor/msgpack approach), so it is exact and
   byte-identical under MLton and Poly/ML. Encoding extracts the mantissa/
   exponent with Real.toManExp / Real.toLargeInt and assembles the bit pattern
   as an IntInf, split into bytes with div/mod (never IntInf.~>>, whose sign
   handling differs across compilers). *)

structure Float :> FLOAT =
struct
  fun ob (v, i) = Word8.toInt (Word8Vector.sub (v, i))
  val nan : real = 0.0 / 0.0

  (* ---- decode from big-endian field bytes (b0 is most significant) ---- *)

  fun f16FromBytes (b0, b1) =
      let val sign = if b0 >= 128 then ~1.0 else 1.0
          val exp  = (b0 mod 128) div 4
          val mant = (b0 mod 4) * 256 + b1
      in
        if exp = 0 then sign * Real.fromInt mant * Math.pow (2.0, ~24.0)
        else if exp = 31 then (if mant = 0 then sign * Real.posInf else nan)
        else sign * (1.0 + Real.fromInt mant / 1024.0) * Math.pow (2.0, Real.fromInt (exp - 15))
      end

  fun bf16FromBytes (b0, b1) =
      let val sign = if b0 >= 128 then ~1.0 else 1.0
          val exp  = (b0 mod 128) * 2 + b1 div 128
          val mant = b1 mod 128
      in
        if exp = 0 then sign * Real.fromInt mant * Math.pow (2.0, ~133.0)
        else if exp = 255 then (if mant = 0 then sign * Real.posInf else nan)
        else sign * (1.0 + Real.fromInt mant / 128.0) * Math.pow (2.0, Real.fromInt (exp - 127))
      end

  fun f32FromBytes (b0, b1, b2, b3) =
      let val sign = if b0 >= 128 then ~1.0 else 1.0
          val exp  = (b0 mod 128) * 2 + b1 div 128
          val mant = (b1 mod 128) * 65536 + b2 * 256 + b3
      in
        if exp = 0 then sign * Real.fromInt mant * Math.pow (2.0, ~149.0)
        else if exp = 255 then (if mant = 0 then sign * Real.posInf else nan)
        else sign * (1.0 + Real.fromInt mant / 8388608.0) * Math.pow (2.0, Real.fromInt (exp - 127))
      end

  fun f64FromBytes (b0, b1, b2, b3, b4, b5, b6, b7) =
      let val sign = if b0 >= 128 then ~1.0 else 1.0
          val exp  = (b0 mod 128) * 16 + b1 div 16
          val mHi  = (b1 mod 16) * 65536 + b2 * 256 + b3
          (* a real: 32 bits do not fit MLton's default int *)
          val mLo  = Real.fromInt b4 * 16777216.0
                     + Real.fromInt (b5 * 65536 + b6 * 256 + b7)
          val mant = Real.fromInt mHi * 4294967296.0 + mLo
      in
        if exp = 0 then sign * mant * Math.pow (2.0, ~1074.0)
        else if exp = 2047 then (if Real.== (mant, 0.0) then sign * Real.posInf else nan)
        else sign * (1.0 + mant / 4503599627370496.0) * Math.pow (2.0, Real.fromInt (exp - 1023))
      end

  fun decodeF16Be (v, i)  = f16FromBytes (ob (v, i), ob (v, i+1))
  fun decodeF16Le (v, i)  = f16FromBytes (ob (v, i+1), ob (v, i))
  fun decodeBf16Be (v, i) = bf16FromBytes (ob (v, i), ob (v, i+1))
  fun decodeBf16Le (v, i) = bf16FromBytes (ob (v, i+1), ob (v, i))
  fun decodeF32Be (v, i)  = f32FromBytes (ob (v, i), ob (v, i+1), ob (v, i+2), ob (v, i+3))
  fun decodeF32Le (v, i)  = f32FromBytes (ob (v, i+3), ob (v, i+2), ob (v, i+1), ob (v, i))
  fun decodeF64Be (v, i)  =
      f64FromBytes (ob (v,i), ob (v,i+1), ob (v,i+2), ob (v,i+3),
                    ob (v,i+4), ob (v,i+5), ob (v,i+6), ob (v,i+7))
  fun decodeF64Le (v, i)  =
      f64FromBytes (ob (v,i+7), ob (v,i+6), ob (v,i+5), ob (v,i+4),
                    ob (v,i+3), ob (v,i+2), ob (v,i+1), ob (v,i))

  (* ---- encode ----
     Assemble the IEEE bit pattern as a non-negative IntInf, then split into
     big-endian bytes with div/mod. Handles zero, inf, NaN, subnormal, and
     overflow-to-inf; rounds the mantissa to nearest (with carry into the
     exponent at the boundary). *)

  fun p2 n = IntInf.pow (2, n)

  fun encodeBits (expBits, mantBits, bias) (r : real) : IntInf.int =
      let
        val mantPow = p2 mantBits                 (* 2^mantBits *)
        val maxExp  = IntInf.toInt (p2 expBits) - 1  (* all-ones exponent field *)
        val signBit = if Real.signBit r then p2 (expBits + mantBits) else 0
        val expField = fn e => IntInf.fromInt e * mantPow
      in
        (* NaN is always the positive quiet one: the sign of a computed NaN
           depends on the host's FPU *)
        if Real.isNan r then expField maxExp + IntInf.div (mantPow, 2)
        else if not (Real.isFinite r) then signBit + expField maxExp
        else if Real.== (r, 0.0) then signBit
        else
          let
            val {man, exp} = Real.toManExp (Real.abs r)  (* |r| = man*2^exp, 0.5<=man<1 *)
            val storedExp = (exp - 1) + bias
          in
            if storedExp >= maxExp then signBit + expField maxExp     (* overflow -> inf *)
            else if storedExp <= 0 then
              (* subnormal / underflow: mantissa = round(|r| / 2^(1-bias-mantBits)) *)
              let val scaled = Real.abs r / Math.pow (2.0, Real.fromInt (1 - bias - mantBits))
                  val m = Real.toLargeInt IEEEReal.TO_NEAREST scaled
              in signBit + m end
            else
              let val frac = man * 2.0 - 1.0    (* in [0,1) *)
                  val m = Real.toLargeInt IEEEReal.TO_NEAREST (frac * Real.fromLargeInt mantPow)
                  val (se, mf) = if m >= mantPow then (storedExp + 1, m - mantPow)
                                 else (storedExp, m)
              in
                if se >= maxExp then signBit + expField maxExp
                else signBit + expField se + mf
              end
          end
      end

  fun bytesBE (bits, nbytes) : Word8Vector.vector =
      Word8Vector.tabulate (nbytes, fn i =>
        Word8.fromInt (IntInf.toInt
          (IntInf.mod (IntInf.div (bits, p2 (8 * (nbytes - 1 - i))), 256))))

  fun bytesLE (bits, nbytes) : Word8Vector.vector =
      Word8Vector.tabulate (nbytes, fn i =>
        Word8.fromInt (IntInf.toInt
          (IntInf.mod (IntInf.div (bits, p2 (8 * i)), 256))))

  val f16bits  = encodeBits (5, 10, 15)
  val bf16bits = encodeBits (8, 7, 127)
  val f32bits  = encodeBits (8, 23, 127)
  val f64bits  = encodeBits (11, 52, 1023)

  fun encodeF16Be r  = bytesBE (f16bits r, 2)
  fun encodeF16Le r  = bytesLE (f16bits r, 2)
  fun encodeBf16Be r = bytesBE (bf16bits r, 2)
  fun encodeBf16Le r = bytesLE (bf16bits r, 2)
  fun encodeF32Be r  = bytesBE (f32bits r, 4)
  fun encodeF32Le r  = bytesLE (f32bits r, 4)
  fun encodeF64Be r  = bytesBE (f64bits r, 8)
  fun encodeF64Le r  = bytesLE (f64bits r, 8)

  (* ==================================================================
     Format-as-value API, bulk codecs, bit patterns and precision helpers.

     Everything below is separate from the sixteen functions above, which
     are unchanged. The kernels here avoid `Math.pow` and `IntInf`: powers
     of two come from `Real.fromManExp` (exact), bit patterns are assembled
     in `Word32` (binary64 as a high and a low `Word32`), and narrowing
     rounds to nearest, ties to even, with an explicit floor-and-compare.
     Every step is exact in binary64
     arithmetic (IEEE 754-2019, section 3.4 for the encodings and section
     4.3.1 for roundTiesToEven), so the results do not depend on the
     compiler. The test suite checks that they equal the sixteen functions
     above on every 16-bit pattern and on seeded 32- and 64-bit patterns.

     Nothing below is evaluated when the structure is loaded: no tables, no
     partial applications, only functions and constants. Keep it so. MLton
     drops unused functions from a program but not start-up work, and it
     splits generated code into chunks by size over the whole program. An
     earlier draft that built a table here made the encoders above 20 to 35%
     slower under MLton 20241230 in programs that used nothing else.
     ================================================================== *)

  datatype format = F16 | BF16 | F32 | F64
  datatype endian = LE | BE

  fun byteSize F16 = 2
    | byteSize BF16 = 2
    | byteSize F32 = 4
    | byteSize F64 = 8

  fun formatName F16 = "f16"
    | formatName BF16 = "bf16"
    | formatName F32 = "f32"
    | formatName F64 = "f64"

  (* 2^e, exact for -1022 <= e <= 1023. Smaller powers are never asked for;
     where one is needed it is the product of two of these, so no operand of
     a product is subnormal. *)
  fun p2r e = Real.fromManExp {man = 1.0, exp = e}

  fun shl (w, n) = Word32.<< (w, n)
  fun shr (w, n) = Word32.>> (w, n)
  fun orb (a, b) = Word32.orb (a, b)
  fun andb (a, b) = Word32.andb (a, b)

  (* ---- bit pattern -> real ----
     One expression covers normal and subnormal values: a subnormal is
     (0 + mant/2^mantBits) * 2^(1 - bias), a normal value
     (1 + mant/2^mantBits) * 2^(exp - bias). Both products are exact, so the
     result is the same real as the `mant * 2^(1 - bias - mantBits)` form
     used by the fixed-name decoders above.

     Note: small test programs that multiply reals in this way have given
     wrong values or crashed under Poly/ML 5.9.2 on arm64. The cause is
     unknown. Whether it happens depends on code or heap layout (changing
     the length of an unrelated table is enough), so the form used here is
     not a known workaround; it only has not been seen to fail. *)

  (* `exp` is the raw exponent field; 0 means subnormal *)
  fun assemble (neg, exp, frac, bias) : real =
      let val lead = if exp = 0 then 0.0 else 1.0
          val e = if exp = 0 then 1 else exp
      in
        (if neg then ~1.0 else 1.0) * (lead + frac) * p2r (e - bias)
      end

  fun bitsToF16 (w : Word32.word) : real =
      let val h = Word32.toInt (andb (w, 0wxFFFF))
          val exp  = (h div 1024) mod 32
          val mant = h mod 1024
          val neg  = h >= 32768
      in
        if exp = 31 then
          (if mant <> 0 then nan else if neg then Real.negInf else Real.posInf)
        else assemble (neg, exp, Real.fromInt mant / 1024.0, 15)
      end

  fun bitsToBf16 (w : Word32.word) : real =
      let val h = Word32.toInt (andb (w, 0wxFFFF))
          val exp  = (h div 128) mod 256
          val mant = h mod 128
          val neg  = h >= 32768
      in
        if exp = 255 then
          (if mant <> 0 then nan else if neg then Real.negInf else Real.posInf)
        else assemble (neg, exp, Real.fromInt mant / 128.0, 127)
      end

  fun bitsToF32 (w : Word32.word) : real =
      let val neg  = shr (w, 0w31) = 0w1
          val exp  = Word32.toInt (andb (shr (w, 0w23), 0wxFF))
          val mant = Word32.toInt (andb (w, 0wx7FFFFF))
      in
        if exp = 255 then
          (if mant <> 0 then nan else if neg then Real.negInf else Real.posInf)
        else assemble (neg, exp, Real.fromInt mant / 8388608.0, 127)
      end

  (* a 32-bit word as a real, through two 16-bit halves: the whole word
     does not fit a 32-bit int *)
  fun w32ToReal (w : Word32.word) : real =
      Real.fromInt (Word32.toInt (shr (w, 0w16))) * 65536.0
      + Real.fromInt (Word32.toInt (andb (w, 0wxFFFF)))

  fun bitsToF64 (hi : Word32.word, lo : Word32.word) : real =
      let val neg  = shr (hi, 0w31) = 0w1
          val exp  = Word32.toInt (andb (shr (hi, 0w20), 0wx7FF))
          val mHi  = Word32.toInt (andb (hi, 0wxFFFFF))
          val mant = Real.fromInt mHi * 4294967296.0 + w32ToReal lo
      in
        if exp = 2047 then
          (if Real.!= (mant, 0.0) then nan else if neg then Real.negInf else Real.posInf)
        else assemble (neg, exp, mant / 4503599627370496.0, 1023)
      end

  (* ---- real -> bit pattern ---- *)

  (* Round a real in [0, 2^24] to the nearest integer, ties to even. *)
  fun rne (x : real) : int =
      let val f = Real.floor x
          val d = x - Real.fromInt f
      in
        if d > 0.5 then f + 1
        else if d < 0.5 then f
        else if f mod 2 = 1 then f + 1
        else f
      end

  (* The narrow formats: at most 32 bits, at most 23 mantissa bits.
       mantW    mantissa bits
       mantPow  2^mantW
       maxExp   all-ones exponent field
       subExp   exponent of the smallest subnormal: 1 - bias - mantW
       signW, infBits, nanBits   sign bit, +inf and the quiet NaN *)
  type narrow =
       { mantW : Word.word, mantPow : int, maxExp : int, bias : int, subExp : int,
         signW : Word32.word, infBits : Word32.word, nanBits : Word32.word }

  fun narrowBits ({mantW, mantPow, maxExp, bias, subExp, signW, infBits, nanBits} : narrow)
                 (r : real) : Word32.word =
      if Real.isNan r then nanBits
      else
        let val sign = if Real.signBit r then signW else 0w0
        in
          if not (Real.isFinite r) then orb (sign, infBits)
          else if Real.== (r, 0.0) then sign
          else
            let
              val {man, exp} = Real.toManExp (Real.abs r)
              val storedExp = (exp - 1) + bias
            in
              if storedExp >= maxExp then orb (sign, infBits)
              else if exp < subExp then sign    (* |r| < 2^subExp / 2 *)
              else if storedExp <= 0 then
                (* |r| / 2^subExp, which is exact. The sum, not orb: a
                   subnormal that rounds up to 2^mantW becomes the
                   smallest normal *)
                sign + Word32.fromInt (rne (man * p2r (exp - subExp)))
              else
                let val m = rne ((man * 2.0 - 1.0) * Real.fromInt mantPow)
                    val (se, mf) = if m >= mantPow then (storedExp + 1, m - mantPow)
                                   else (storedExp, m)
                in
                  if se >= maxExp then orb (sign, infBits)
                  else sign + shl (Word32.fromInt se, mantW) + Word32.fromInt mf
                end
            end
        end

  fun realToF16 r =
      narrowBits {mantW = 0w10, mantPow = 1024, maxExp = 31, bias = 15, subExp = ~24,
                  signW = 0wx8000, infBits = 0wx7C00, nanBits = 0wx7E00} r
  fun realToBf16 r =
      narrowBits {mantW = 0w7, mantPow = 128, maxExp = 255, bias = 127, subExp = ~133,
                  signW = 0wx8000, infBits = 0wx7F80, nanBits = 0wx7FC0} r
  fun realToF32 r =
      narrowBits {mantW = 0w23, mantPow = 8388608, maxExp = 255, bias = 127, subExp = ~149,
                  signW = 0wx80000000, infBits = 0wx7F800000, nanBits = 0wx7FC00000} r

  (* Split an integer-valued real in [0, 2^53) into (high 21 bits, low 32). *)
  fun splitMant (x : real) : Word32.word * Word32.word =
      let val hi = Real.floor (x / 4294967296.0)
          val lo = x - Real.fromInt hi * 4294967296.0
          val lh = Real.floor (lo / 65536.0)
          val ll = Real.floor (lo - Real.fromInt lh * 65536.0)
      in
        (Word32.fromInt hi, orb (shl (Word32.fromInt lh, 0w16), Word32.fromInt ll))
      end

  (* binary64 is the width of `real`, so nothing is rounded here. *)
  fun realToF64 (r : real) : Word32.word * Word32.word =
      if Real.isNan r then (0wx7FF80000, 0w0)
      else
        let val sign : Word32.word = if Real.signBit r then 0wx80000000 else 0w0
        in
          if not (Real.isFinite r) then (orb (sign, 0wx7FF00000), 0w0)
          else if Real.== (r, 0.0) then (sign, 0w0)
          else
            let
              val {man, exp} = Real.toManExp (Real.abs r)
              val storedExp = (exp - 1) + 1023
            in
              if storedExp <= 0 then
                (* |r| / 2^-1074: an integer below 2^52 *)
                let val (hi, lo) = splitMant (man * p2r (exp + 1074))
                in (orb (sign, hi), lo) end
              else
                let val (hi, lo) = splitMant ((man * 2.0 - 1.0) * 4503599627370496.0)
                in (sign + shl (Word32.fromInt storedExp, 0w20) + hi, lo) end
            end
        end

  fun toBits16 r = realToF16 r
  fun toBitsBf16 r = realToBf16 r
  fun toBits32 r = realToF32 r
  fun toBits64 r = realToF64 r
  fun fromBits16 w = bitsToF16 w
  fun fromBitsBf16 w = bitsToBf16 w
  fun fromBits32 w = bitsToF32 w
  fun fromBits64 hl = bitsToF64 hl

  (* ---- bytes <-> bit pattern, over any indexed byte container ---- *)

  fun rd sub (c, i) : Word32.word = Word32.fromInt (Word8.toInt (sub (c, i)))
  fun rd16 sub BE (c, i) = orb (shl (rd sub (c, i), 0w8), rd sub (c, i + 1))
    | rd16 sub LE (c, i) = orb (shl (rd sub (c, i + 1), 0w8), rd sub (c, i))
  fun rd32 sub BE (c, i) = orb (shl (rd16 sub BE (c, i), 0w16), rd16 sub BE (c, i + 2))
    | rd32 sub LE (c, i) = orb (shl (rd16 sub LE (c, i + 2), 0w16), rd16 sub LE (c, i))
  fun rd64 sub BE (c, i) = (rd32 sub BE (c, i), rd32 sub BE (c, i + 4))
    | rd64 sub LE (c, i) = (rd32 sub LE (c, i + 4), rd32 sub LE (c, i))

  (* No bounds check of its own: callers check the whole range first. *)
  fun reader sub (fmt, ord) =
      case fmt of
        F16  => (fn ci => bitsToF16 (rd16 sub ord ci))
      | BF16 => (fn ci => bitsToBf16 (rd16 sub ord ci))
      | F32  => (fn ci => bitsToF32 (rd32 sub ord ci))
      | F64  => (fn ci => bitsToF64 (rd64 sub ord ci))

  fun byteOf (w : Word32.word, sh) : Word8.word =
      Word8.fromInt (Word32.toInt (andb (shr (w, sh), 0wxFF)))

  fun wr16 upd BE (c, i, w) = (upd (c, i, byteOf (w, 0w8)); upd (c, i + 1, byteOf (w, 0w0)))
    | wr16 upd LE (c, i, w) = (upd (c, i, byteOf (w, 0w0)); upd (c, i + 1, byteOf (w, 0w8)))
  fun wr32 upd BE (c, i, w) = (wr16 upd BE (c, i, shr (w, 0w16)); wr16 upd BE (c, i + 2, w))
    | wr32 upd LE (c, i, w) = (wr16 upd LE (c, i, w); wr16 upd LE (c, i + 2, shr (w, 0w16)))
  fun wr64 upd BE (c, i, (hi, lo)) = (wr32 upd BE (c, i, hi); wr32 upd BE (c, i + 4, lo))
    | wr64 upd LE (c, i, (hi, lo)) = (wr32 upd LE (c, i, lo); wr32 upd LE (c, i + 4, hi))

  fun writer upd (fmt, ord) =
      case fmt of
        F16  => (fn (c, i, r) => wr16 upd ord (c, i, realToF16 r))
      | BF16 => (fn (c, i, r) => wr16 upd ord (c, i, realToBf16 r))
      | F32  => (fn (c, i, r) => wr32 upd ord (c, i, realToF32 r))
      | F64  => (fn (c, i, r) => wr64 upd ord (c, i, realToF64 r))

  (* ---- scalar codecs ---- *)

  (* `i > length - n` rather than `i + n > length`: no int overflow. *)
  fun decode fo =
      let val n = byteSize (#1 fo)
          val k = reader Word8Vector.sub fo
      in
        fn (v, i) =>
          if i < 0 orelse i > Word8Vector.length v - n then raise Subscript
          else k (v, i)
      end

  fun decodeOpt fo =
      let val n = byteSize (#1 fo)
          val k = reader Word8Vector.sub fo
      in
        fn (v, i) =>
          if i < 0 orelse i > Word8Vector.length v - n then NONE
          else SOME (k (v, i))
      end

  fun decodeArr fo =
      let val n = byteSize (#1 fo)
          val k = reader Word8Array.sub fo
      in
        fn (a, i) =>
          if i < 0 orelse i > Word8Array.length a - n then raise Subscript
          else k (a, i)
      end

  fun encodeInto fo =
      let val n = byteSize (#1 fo)
          val k = writer Word8Array.update fo
      in
        fn (a, i, r) =>
          if i < 0 orelse i > Word8Array.length a - n then raise Subscript
          else k (a, i, r)
      end

  fun encode (fmt, ord) =
      let
        val n = byteSize fmt
        val bits = case fmt of
                     F16  => (fn r => (0w0, realToF16 r))
                   | BF16 => (fn r => (0w0, realToBf16 r))
                   | F32  => (fn r => (0w0, realToF32 r))
                   | F64  => realToF64
        (* k counts bytes from the least significant one *)
        fun pick (hi, lo) k =
            if k < 4 then byteOf (lo, Word.fromInt (8 * k))
            else byteOf (hi, Word.fromInt (8 * (k - 4)))
      in
        case ord of
          BE => (fn r => let val hl = bits r
                         in Word8Vector.tabulate (n, fn i => pick hl (n - 1 - i)) end)
        | LE => (fn r => let val hl = bits r
                         in Word8Vector.tabulate (n, fn i => pick hl i) end)
      end

  (* ---- bulk codecs ---- *)

  fun decodeMany fo =
      let val n = byteSize (#1 fo)
          val k = reader Word8Vector.sub fo
      in
        fn sl =>
          let val (v, start, len) = Word8VectorSlice.base sl
          in
            if len mod n <> 0 then raise Size
            else Vector.tabulate (len div n, fn j => k (v, start + j * n))
          end
      end

  fun decodeInto fo =
      let val n = byteSize (#1 fo)
          val k = reader Word8Vector.sub fo
      in
        fn (sl, dst, di) =>
          let
            val (v, start, len) = Word8VectorSlice.base sl
            val count = len div n
            fun go j =
                if j >= count then ()
                else (Array.update (dst, di + j, k (v, start + j * n)); go (j + 1))
          in
            if len mod n <> 0 then raise Size
            else if di < 0 orelse di > Array.length dst - count then raise Subscript
            else go 0
          end
      end

  fun encodeManyInto fo =
      let val n = byteSize (#1 fo)
          val k = writer Word8Array.update fo
      in
        fn (a, i, src) =>
          let
            val count = Vector.length src
            fun go j =
                if j >= count then ()
                else (k (a, i + j * n, Vector.sub (src, j)); go (j + 1))
          in
            (* count <= (length - i) div n, so i + count * n cannot overflow *)
            if i < 0 orelse i > Word8Array.length a
               orelse count > (Word8Array.length a - i) div n
            then raise Subscript
            else go 0
          end
      end

  fun encodeMany fo =
      let val n = byteSize (#1 fo)
          val into = encodeManyInto fo
      in
        fn src =>
          let val count = Vector.length src
          in
            if count > Word8Vector.maxLen div n then raise Size
            else
              let val a = Word8Array.array (count * n, 0w0)
              in into (a, 0, src); Word8Array.vector a end
          end
      end

  (* ---- precision helpers ---- *)

  fun roundTo F16 r  = bitsToF16 (realToF16 r)
    | roundTo BF16 r = bitsToBf16 (realToBf16 r)
    | roundTo F32 r  = bitsToF32 (realToF32 r)
    | roundTo F64 r  = r

  fun fits F64 _ = true
    | fits fmt r = Real.isNan r orelse Real.== (roundTo fmt r, r)

  (* RFC 8949 section 4.2.2 (preferred serialization): the shortest of
     binary16, binary32 and binary64 that holds the value exactly. *)
  fun shortestFormat r =
      if fits F16 r then F16 else if fits F32 r then F32 else F64

  (* (exponent bits, mantissa bits) *)
  fun layout F16 = (5, 10)
    | layout BF16 = (8, 7)
    | layout F32 = (8, 23)
    | layout F64 = (11, 52)

  (* A format value as (high, low) words; high is 0 for the narrow ones. *)
  fun bitsOf F16 r  = (0w0, realToF16 r)
    | bitsOf BF16 r = (0w0, realToBf16 r)
    | bitsOf F32 r  = (0w0, realToF32 r)
    | bitsOf F64 r  = realToF64 r
  fun ofBits F16 (_, lo)  = bitsToF16 lo
    | ofBits BF16 (_, lo) = bitsToBf16 lo
    | ofBits F32 (_, lo)  = bitsToF32 lo
    | ofBits F64 hl       = bitsToF64 hl

  fun inc (hi : Word32.word, lo : Word32.word) =
      if lo = 0wxFFFFFFFF then (hi + 0w1, 0w0) else (hi, lo + 0w1)
  fun dec (hi : Word32.word, lo : Word32.word) =
      if lo = 0w0 then (hi - 0w1, 0wxFFFFFFFF) else (hi, lo - 0w1)

  (* the sign bit alone, as (high, low) *)
  fun signWords F16 = (0w0, 0wx8000)
    | signWords BF16 = (0w0, 0wx8000)
    | signWords F32 = (0w0, 0wx80000000)
    | signWords F64 = (0wx80000000, 0w0) : Word32.word * Word32.word

  fun minSubnormal fmt = ofBits fmt (0w0, 0w1)

  fun biasOf fmt =
      Word32.toInt (shl (0w1, Word.fromInt (#1 (layout fmt)) - 0w1)) - 1

  fun minNormal fmt = p2r (1 - biasOf fmt)

  fun maxFinite fmt =
      case fmt of
        F16  => bitsToF16 0wx7BFF
      | BF16 => bitsToBf16 0wx7F7F
      | F32  => bitsToF32 0wx7F7FFFFF
      | F64  => bitsToF64 (0wx7FEFFFFF, 0wxFFFFFFFF)

  (* Least value of the format above x (IEEE 754-2019 section 5.3.1 nextUp,
     extended to an x the format cannot hold). *)
  fun nextUp fmt x =
      if Real.isNan x then x
      else
        let val y = roundTo fmt x
        in
          if y > x then y
          else if Real.== (y, 0.0) then minSubnormal fmt
          else if y > 0.0 then
            (if Real.isFinite y then ofBits fmt (inc (bitsOf fmt y)) else y)
          else ofBits fmt (dec (bitsOf fmt y))
        end

  fun nextDown fmt x =
      if Real.isNan x then x
      else
        let val y = roundTo fmt x
        in
          if y < x then y
          else if Real.== (y, 0.0) then
            let val (sh, sl) = signWords fmt in ofBits fmt (sh, orb (sl, 0w1)) end
          else if y < 0.0 then
            (if Real.isFinite y then ofBits fmt (inc (bitsOf fmt y)) else y)
          else ofBits fmt (dec (bitsOf fmt y))
        end

  (* Spacing of the format's values in the binade that holds |x|. *)
  fun ulp fmt x =
      if Real.isNan x then x
      else if not (Real.isFinite x) then Real.posInf
      else
        let
          val (_, mb) = layout fmt
          val bias = biasOf fmt
          val emin = 1 - bias
          val e = if Real.== (x, 0.0) then emin
                  else #exp (Real.toManExp (Real.abs x)) - 1
          val e = if e < emin then emin else if e > bias then bias else e
        in
          p2r e * p2r (~ mb)    (* exact; down to 2^-1074 for F64 *)
        end
end
