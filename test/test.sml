(* Tests for sml-safetensors. The BLOB is a real safetensors image built BY HAND
   from the published spec by an independent Python serializer (tools/gen_reference.py:
   8-byte LE header length, JSON header, then little-endian row-major buffers). The
   expected shapes are exact ints; decoded float payloads are compared within an
   epsilon (so the suite output is byte-identical across MLton and Poly/ML). The
   fixture carries F32/F16/BF16 tensors, an I32 tensor (which `get` must reject),
   and a `__metadata__` map. *)

structure Tests =
struct
  open Harness
  structure S = Safetensors

  (* --- golden blob + expected values (from tools/gen_reference.py) --- *)
  val BLOB : Word8Vector.vector =
      Word8Vector.fromList [
      0wxFE,0wx00,0wx00,0wx00,0wx00,0wx00,0wx00,0wx00,0wx7B,0wx22,0wx77,0wx22,0wx3A,0wx7B,0wx22,0wx64,0wx74,0wx79,0wx70,0wx65,0wx22,0wx3A,0wx22,0wx46,0wx33,0wx32,0wx22,0wx2C,0wx22,0wx73,0wx68,0wx61,0wx70,0wx65,0wx22,0wx3A,0wx5B,0wx32,0wx2C,0wx32,0wx5D,0wx2C,0wx22,0wx64,0wx61,0wx74,0wx61,0wx5F,0wx6F,0wx66,0wx66,0wx73,0wx65,0wx74,0wx73,0wx22,0wx3A,0wx5B,0wx30,0wx2C,0wx31,0wx36,0wx5D,0wx7D,0wx2C,0wx22,0wx62,0wx22,0wx3A,0wx7B,0wx22,0wx64,0wx74,0wx79,0wx70,0wx65,0wx22,0wx3A,0wx22,0wx46,0wx31,0wx36,0wx22,0wx2C,0wx22,0wx73,0wx68,0wx61,0wx70,0wx65,0wx22,0wx3A,0wx5B,0wx33,0wx5D,0wx2C,0wx22,0wx64,0wx61,0wx74,0wx61,0wx5F,0wx6F,0wx66,0wx66,0wx73,0wx65,0wx74,0wx73,0wx22,0wx3A,0wx5B,0wx31,0wx36,0wx2C,0wx32,0wx32,0wx5D,0wx7D,0wx2C,0wx22,0wx65,0wx22,0wx3A,0wx7B,0wx22,0wx64,0wx74,0wx79,0wx70,0wx65,0wx22,0wx3A,0wx22,0wx42,0wx46,0wx31,0wx36,0wx22,0wx2C,0wx22,0wx73,0wx68,0wx61,0wx70,0wx65,0wx22,0wx3A,0wx5B,0wx32,0wx5D,0wx2C,0wx22,0wx64,0wx61,0wx74,0wx61,0wx5F,0wx6F,0wx66,0wx66,0wx73,0wx65,0wx74,0wx73,0wx22,0wx3A,0wx5B,0wx32,0wx32,0wx2C,0wx32,0wx36,0wx5D,0wx7D,0wx2C,0wx22,0wx6E,0wx22,0wx3A,0wx7B,0wx22,0wx64,0wx74,0wx79,0wx70,0wx65,0wx22,0wx3A,0wx22,0wx49,0wx33,0wx32,0wx22,0wx2C,0wx22,0wx73,0wx68,0wx61,0wx70,0wx65,0wx22,0wx3A,0wx5B,0wx32,0wx5D,0wx2C,0wx22,0wx64,0wx61,0wx74,0wx61,0wx5F,0wx6F,0wx66,0wx66,0wx73,0wx65,0wx74,0wx73,0wx22,0wx3A,0wx5B,0wx32,0wx36,0wx2C,0wx33,0wx34,0wx5D,0wx7D,0wx2C,0wx22,0wx5F,0wx5F,0wx6D,0wx65,0wx74,0wx61,0wx64,0wx61,0wx74,0wx61,0wx5F,0wx5F,0wx22,0wx3A,0wx7B,0wx22,0wx66,0wx6F,0wx72,0wx6D,0wx61,0wx74,0wx22,0wx3A,0wx22,0wx70,0wx74,0wx22,0wx7D,0wx7D,0wx00,0wx00,0wxC0,0wx3F,0wx00,0wx00,0wx20,0wxC0,0wx00,0wx00,0wx50,0wx40,0wx00,0wx00,0wx80,0wxC0,0wx00,0wx38,0wx00,0wxB4,0wx00,0wx40,0wx80,0wx3F,0wxCD,0wx3D,0wx07,0wx00,0wx00,0wx00,0wxFD,0wxFF,0wxFF,0wxFF]

  val W_F32  = [1.5, ~2.5, 3.25, ~4.0]     (* shape [2,2] *)
  val B_F16  = [0.5, ~0.25, 2.0]           (* shape [3]   *)
  val E_BF16 = [1.0, 0.1000976562]         (* shape [2]   (bf16 of 0.1) *)

  fun vecEq eps (xs, v) =
      length xs = Vector.length v andalso
      let fun go (i, []) = true
            | go (i, x :: r) = Real.abs (x - Vector.sub (v, i)) <= eps andalso go (i + 1, r)
      in go (0, xs) end

  fun run () =
    let
      val m = S.parse BLOB

      val () = section "parse: names / metadata / contains"
      val () = checkStringList "names (header order, no __metadata__)"
                 (["w","b","e","n"], S.names m)
      val () = check "metadata format=pt" (S.metadata m = [("format","pt")])
      val () = check "contains w"   (S.contains m "w")
      val () = check "not contains z" (not (S.contains m "z"))

      val () = section "dtypeOf / shapeOf"
      val () = checkString "dtypeOf w = F32"  ("F32",  S.dtypeName (S.dtypeOf m "w"))
      val () = checkString "dtypeOf b = F16"  ("F16",  S.dtypeName (S.dtypeOf m "b"))
      val () = checkString "dtypeOf e = BF16" ("BF16", S.dtypeName (S.dtypeOf m "e"))
      val () = checkString "dtypeOf n = I32"  ("I32",  S.dtypeName (S.dtypeOf m "n"))
      val () = checkIntList "shapeOf w = [2,2]" ([2,2], S.shapeOf m "w")
      val () = checkIntList "shapeOf b = [3]"   ([3],   S.shapeOf m "b")
      val () = checkIntList "shapeOf e = [2]"   ([2],   S.shapeOf m "e")

      val () = section "get: F32 / F16 / BF16 dequantize"
      val () = check "get w (F32) values"  (vecEq 1E~6 (W_F32,  #data (S.get m "w")))
      val () = check "get b (F16) values"  (vecEq 1E~6 (B_F16,  #data (S.get m "b")))
      val () = check "get e (BF16) values" (vecEq 1E~6 (E_BF16, #data (S.get m "e")))
      val () = checkIntList "get w shape" ([2,2], #shape (S.get m "w"))

      val () = section "documented errors (Safetensors, never raw Subscript)"
      val () = checkRaises "parse short file"
                 (fn () => S.parse (Word8Vector.fromList [0w1,0w2,0w3]))
      val () = checkRaises "get unknown name"    (fn () => S.get m "nope")
      val () = checkRaises "get non-float (I32)"  (fn () => S.get m "n")

      (* A small image: length prefix, header text, then n zero data bytes. *)
      fun prefix bytes = Word8Vector.fromList (List.map Word8.fromInt bytes)
      fun image (header, n) =
          let val len = String.size header
          in Word8Vector.concat
               [ prefix [len mod 256, len div 256, 0, 0, 0, 0, 0, 0]
               , Byte.stringToBytes header
               , Word8Vector.tabulate (n, fn _ => 0w0) ]
          end
      fun tensor (name, dt, shape, b, e) =
          "\"" ^ name ^ "\":{\"dtype\":\"" ^ dt ^ "\",\"shape\":" ^ shape
          ^ ",\"data_offsets\":[" ^ Int.toString b ^ "," ^ Int.toString e ^ "]}"
      fun one (dt, shape, n) = image ("{" ^ tensor ("t", dt, shape, 0, n) ^ "}", n)
      (* The message `parse` fails with, or the name of any other outcome. *)
      fun failure v =
          (ignore (S.parse v); "no exception")
          handle S.Safetensors msg => msg | e => "raw " ^ exnName e

      val () = section "header length near the int limits"
      val tooLong = "truncated: header length exceeds file"
      val () = checkString "2^31 - 1" (tooLong, failure (prefix [255,255,255,127,0,0,0,0]))
      val () = checkString "2^31"     (tooLong, failure (prefix [0,0,0,128,0,0,0,0]))
      val () = checkString "2^62 - 1" (tooLong, failure (prefix [255,255,255,255,255,255,255,63]))
      val () = checkString "2^64 - 1" (tooLong, failure (prefix [255,255,255,255,255,255,255,255]))
      val () = checkString "one past the end" (tooLong, failure (prefix [3,0,0,0,0,0,0,0,123,125]))
      val () = checkString "exactly the file" ("no exception", failure (prefix [2,0,0,0,0,0,0,0,123,125]))

      val () = section "large and negative dimensions"
      val badSpan = "tensor \"t\": byte span <> product(shape) * sizeof(dtype)"
      val negative = "tensor \"t\": negative dimension"
      val () = checkString "product 2^32" (badSpan, failure (one ("F32", "[65536,65536]", 0)))
      val () = checkString "product (2^31-1)^3"
                 (badSpan, failure (one ("F32", "[2147483647,2147483647,2147483647]", 0)))
      val () = checkString "product fits, byte count does not"
                 (badSpan, failure (one ("F64", "[1073741824]", 0)))
      val () = checkIntList "zero-element tensor with large dimensions"
                 ([65536,65536,0],
                  S.shapeOf (S.parse (one ("F32", "[65536,65536,0]", 0))) "t"
                  handle _ => [])
      val () = checkString "two negatives cancelling" (negative, failure (one ("F32", "[-2,-2]", 16)))
      val () = checkString "negative times zero" (negative, failure (one ("F32", "[-2,0]", 0)))
      val () = checkString "scalar (empty shape)" ("no exception", failure (one ("F32", "[]", 4)))

      val () = section "unsigned dtypes"
      fun unsigned (name, size) =
          checkString (name ^ " parses, " ^ Int.toString size ^ " bytes each")
            (name ^ "/" ^ Int.toString size,
             let val dt = S.dtypeOf (S.parse (one (name, "[3]", 3 * size))) "t"
             in S.dtypeName dt ^ "/" ^ Int.toString (S.dtypeSize dt) end
             handle S.Safetensors msg => msg)
      val () = List.app unsigned [("U8", 1), ("U16", 2), ("U32", 4), ("U64", 8)]
      val () = checkString "get rejects U16"
                 ("get: dtype U16 is not floating-point",
                  (ignore (S.get (S.parse (one ("U16", "[1]", 2))) "t"); "no exception")
                  handle S.Safetensors msg => msg)
      val () = checkString "unknown dtype" ("unknown dtype: U128", failure (one ("U128", "[1]", 16)))

      val () = section "duplicate header keys"
      val () = checkString "tensor name twice"
                 ("duplicate tensor name: a",
                  failure (image ("{" ^ tensor ("a", "U8", "[1]", 0, 1) ^ ","
                                  ^ tensor ("a", "U8", "[2]", 1, 3) ^ "}", 3)))
      val () = checkString "__metadata__ twice"
                 ("duplicate __metadata__",
                  failure (image ("{\"__metadata__\":{},\"__metadata__\":{}}", 0)))
      val () = checkString "distinct names"
                 ("no exception",
                  failure (image ("{" ^ tensor ("a", "U8", "[1]", 0, 1) ^ ","
                                  ^ tensor ("b", "U8", "[2]", 1, 3) ^ "}", 3)))
    in
      Harness.run ()
    end
end
