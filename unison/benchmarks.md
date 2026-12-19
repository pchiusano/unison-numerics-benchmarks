# Unison `Loop` benchmarks

The Unison side of the benchmarks: each one is a definition below, run by `bench` (untimed
for 2 s, so that the JIT has compiled it, then at least 4 times and for at least 1 s). The result of `run results` is one line per benchmark,
`key|nanoseconds per run|result`, which `scripts/regenerate.py` reads.

Needs a build of `unison` with `Loop` (the `numerics` branch of [pchiusano/unison](https://github.com/pchiusano/unison/tree/numerics)), run with
the JIT on:

```
UNISON_JIT=on unison transcript unison/benchmarks.md
```

Every input is a `Float` of 64 bits: `x_i = (i * 7919 mod 1000003) / 1000003`.

``` ucm :hide
scratch/main> builtins.mergeio
```

``` unison :hide
use Universal < > <= >= ==

Loop.range : Nat -> Nat -> Loop p (Nest One) Nat
Loop.range start stop =
  use Nat +
  fromZero = Loop.expand (Loop.scalar (Nat.drop stop start))
  if start == 0 then fromZero else Loop.map (i -> i + start) fromZero

Loop.fromArray : PrimitiveArray a -> Loop p (Nest One) a
Loop.fromArray a = Loop.read a (Loop.range 0 (PrimitiveArray.size a))

Loop.fromBoxedArray : ImmutableArray a -> Loop p (Nest One) a
Loop.fromBoxedArray a = Loop.readBoxed a (Loop.range 0 (ImmutableArray.size a))

Loop.run : Loop () One r ->{Exception} r
Loop.run l = match Loop.runOptional l with
  Some r -> r
  None -> Exception.raise (Failure (typeLink Loop) "Loop.run: the result is empty" (Any ()))

-- Derived from Loop.transduce, as in the branch's Loop/library.u; the runtime compiles
-- each as fast as a builtin.
Loop.map : (a -> b) -> Loop p d a -> Loop p d b
Loop.map f = Loop.transduce () (_ x -> Loop.Step.Emit () (f x))

Loop.filter : (a -> Boolean) -> Loop p d a -> Loop p d a
Loop.filter keep = Loop.transduce () (_ x -> if keep x then Loop.Step.Emit () x else Loop.Step.Skip ())

Loop.takeThrough : (a -> Boolean) -> Loop p d a -> Loop p d a
Loop.takeThrough p = Loop.transduce () (_ x -> if p x then Loop.Step.Last x else Loop.Step.Emit () x)

Loop.scanLeft : b -> (b -> a -> b) -> Loop p d a -> Loop p d b
Loop.scanLeft z f =
  both s = Loop.Step.Emit s s
  Loop.transduce z (s x -> both (f s x))

-- The benchmarks

-- the sum of (3x + 1)^2 over the elements greater than 0.5
filterMapSum : PrimitiveArray Float ->{Exception} Float
filterMapSum x =
  use Float * +
  kept = Loop.filter (e -> Float.gt e 0.5) (Loop.fromArray x)
  Loop.run (Loop.reduce 0.0 (+) (Loop.map (e -> (e * 3.0 + 1.0) * (e * 3.0 + 1.0)) kept))

dot : PrimitiveArray Float -> PrimitiveArray Float ->{Exception} Float
dot x y =
  use Float * +
  Loop.run (Loop.reduce 0.0 (+) (Loop.zipWith (*) (Loop.fromArray x) (Loop.fromArray y)))

-- one pass, a reduce of a triple. (Float.lt and Float.gt: IEEE comparisons, as NumPy's.
-- Universal.< is a total order of Floats, with NaNs and the two zeros in places of their
-- own, which takes a few more steps)
minMaxSum : PrimitiveArray Float ->{Exception} (Float, Float, Float)
minMaxSum x =
  use Float +
  step = cases
    (a, b, c), (d, e, f) -> (if Float.lt d a then d else a, if Float.gt e b then e else b, c + f)
  Loop.run (Loop.reduce (1.0e300, -1.0e300, 0.0) step (Loop.map (e -> (e, e, e)) (Loop.fromArray x)))

-- the rows of an array, by where each starts (and, last, where the last ends)
rowsOf : PrimitiveArray Nat -> PrimitiveArray a -> Loop p (Nest (Nest One)) a
rowsOf starts vals =
  use Nat +
  r = Loop.range 0 (Nat.drop (PrimitiveArray.size starts) 1)
  s = Loop.read starts r
  js = Loop.expand (Loop.zipWith Nat.drop (Loop.read starts (Loop.map Nat.increment r)) s)
  Loop.read vals (Loop.zipWith (+) (Loop.broadcast s js) js)

-- each row's variance (of its elements about its mean)
variance : Loop p (Nest d) Float -> Loop p d Float
variance l =
  use Float * + - /
  n = Loop.reduce 0.0 (+) (Loop.map (_ -> 1.0) l)
  m = Loop.zipWith (/) (Loop.reduce 0.0 (+) l) n
  d = Loop.zipWith (e mu -> (e - mu) * (e - mu)) l (Loop.broadcast m l)
  Loop.zipWith (/) (Loop.reduce 0.0 (+) d) n

-- the variance of each row, summed
rowVariances : PrimitiveArray Nat -> PrimitiveArray Float ->{Exception} Float
rowVariances starts vals =
  use Float +
  Loop.run (Loop.reduce 0.0 (+) (variance (rowsOf starts vals)))

-- a sparse matrix (compressed rows: where each row starts, its values and their columns)
-- times a vector, the result summed
csrTimesVector : PrimitiveArray Nat -> PrimitiveArray Float -> PrimitiveArray Nat -> PrimitiveArray Float ->{Exception} Float
csrTimesVector starts vals cols v =
  use Float * +
  products = Loop.zipWith (*) (rowsOf starts vals) (Loop.read v (rowsOf starts cols))
  Loop.run (Loop.reduce 0.0 (+) (Loop.reduce 0.0 (+) products))

-- a moving average whose step is clipped: an element moves it by at most 0.001, so an
-- outlier can't drag it far. Not linear, so it has no closed form, and isn't a fold of
-- affine maps: a left fold of any function
clippedEma : PrimitiveArray Float ->{Exception} Float
clippedEma x =
  use Float * + -
  step s e = s + 0.01 * Float.max -0.1 (Float.min 0.1 (e - s))
  Loop.run (Loop.foldLeft 0.0 step (Loop.fromArray x))

-- an exponential moving average, s -> 0.99 s + 0.01 e, as a fold of the steps' affine maps: (a, b) is s -> a s + b, and maps
-- compose in order. Composition is associative, so it is a Loop.fold, which combines
-- each block of 8 as a tree and carries the running value once per block
emaFold : PrimitiveArray Float ->{Exception} Float
emaFold x =
  use Float * +
  compose = cases (a1, b1), (a2, b2) -> (a1 * a2, b1 * a2 + b2)
  match Loop.run (Loop.fold (1.0, 0.0) compose (Loop.map (e -> (0.99, 0.01 * e)) (Loop.fromArray x))) with
    (_, b) -> b

-- the same average by its closed form, as NumPy's side has it: over a chunk of k elements
-- the average goes from s to 0.99^k s + sum_j w_(C-k+j) e_j, where w_i = 0.01 * 0.99^(C-1-i)
-- are fixed weights (computed once, outside the timing). So each chunk is a dot product
-- with the weights, and a left fold over the chunks' results carries the average
emaChunked : PrimitiveArray Float -> PrimitiveArray Float ->{Exception} Float
emaChunked weights x =
  use Nat * + /
  c = PrimitiveArray.size weights
  n = PrimitiveArray.size x
  chunks = Loop.range 0 (Nat.drop (n + c) 1 / c)
  start = Loop.map (i -> i * c) chunks
  len = Loop.map (s -> if Nat.drop n s < c then Nat.drop n s else c) start
  js = Loop.expand len
  elements = Loop.read x (Loop.zipWith (+) (Loop.broadcast start js) js)
  w = Loop.read weights (Loop.zipWith (+) (Loop.broadcast (Loop.map (k -> Nat.drop c k) len) js) js)
  dots = Loop.reduce 0.0 (Float.+) (Loop.zipWith (Float.*) elements w)
  decays = Loop.map (k -> Float.pow 0.99 (Nat.toFloat k)) len
  step s = cases (d, decay) -> decay Float.* s Float.+ d
  Loop.run (Loop.foldLeft 0.0 step (Loop.zipWith (d k -> (d, k)) dots decays))

type Shape = Circle Float | Rect Float Float | Triangle Float Float

area : Shape -> Float
area = cases
  Circle r -> 3.14159 * r * r
  Rect w h -> w * h
  Triangle b h -> 0.5 * b * h

-- the total area of an array of shapes. The run lays the array out as columns of numbers
-- (which constructor, then its fields) the first time it reads it, and keeps them with the
-- array; the match in `area` becomes a branch on the constructor
totalArea : ImmutableArray Shape ->{Exception} Float
totalArea shapes = Loop.run (Loop.reduce 0.0 (Float.+) (Loop.map area (Loop.fromBoxedArray shapes)))

-- a new array of the same values: it has no columns yet, so the first run that reads it lays
-- it out again (copying it is a pass over its 10M pointers)
freshCopy : ImmutableArray a ->{IO, Exception} ImmutableArray a
freshCopy a =
  n = ImmutableArray.size a
  m = IO.array n
  ImmutableArray.copyTo! m 0 a 0 n
  MutableArray.freeze! m

-- how many elements until the running sum passes a bound: the loop stops there
countUntil : Float -> PrimitiveArray Float ->{Exception} Nat
countUntil bound x =
  through = Loop.takeThrough (s -> Float.gt s bound) (Loop.scanLeft 0.0 (Float.+) (Loop.fromArray x))
  Loop.run (Loop.reduce 0 (Nat.+) (Loop.map (_ -> 1) through))

-- The harness

now : '{IO} Nat
now = do
  use Nat * +
  match Clock.internals.monotonic () with
    Right t -> Int.truncate0 (Clock.internals.sec t) * 1000000000 + Clock.internals.nsec t
    Left _ -> 0

repeat : Nat -> '{g} () ->{g} ()
repeat n act = if n == 0 then () else
  act()
  repeat (Nat.drop n 1) act

-- `key|nanoseconds per run|result`. The result's text is worked out once, outside the
-- timing (the text of a Float takes longer than a small run)
bench : Text -> Nat -> (a -> Text) -> '{IO, Exception} a ->{IO, Exception} Text
bench key elements shown act =
  use Nat /
  use Text ++
  r = 20000000 / elements
  reps = if r < 4 then 4 else r
  value = shown act()
  w0 = now()
  warm _ = if Nat.drop now() w0 < 2000000000 then
      _ = act()
      warm ()
    else ()
  warm ()
  -- runs `reps` times, doubled until that takes at least a second
  measure k =
    t0 = now()
    repeat k do
      _ = act()
      ()
    t = Nat.drop now() t0
    if t < 1000000000 then measure (k Nat.* 2) else t / k
  key ++ "|" ++ Nat.toText (measure reps) ++ "|" ++ value

floatsBy : Nat -> (Nat -> Float) ->{IO, Exception} PrimitiveArray Float
floatsBy n f = MutablePrimitiveArray.freeze (Loop.Sink.run (Loop.Sink.collect MutablePrimitiveArray.Floats.IO.new (Loop.map f (Loop.range 0 n))))

natsBy : Nat -> (Nat -> Nat) ->{IO, Exception} PrimitiveArray Nat
natsBy n f = MutablePrimitiveArray.freeze (Loop.Sink.run (Loop.Sink.collect MutablePrimitiveArray.Nats.IO.new (Loop.map f (Loop.range 0 n))))

xOf : Nat -> Float
xOf i = Nat.toFloat (Nat.mod (i Nat.* 7919) 1000003) Float./ 1000003.0

-- shape i: which kind by (i * 7919) mod 3, its sizes x_i and x_(i+1)
shapeOf : Nat -> Shape
shapeOf i =
  use Nat * +
  match Nat.mod (i * 7919) 3 with
    0 -> Circle (xOf i)
    1 -> Rect (xOf i) (xOf (i + 1))
    _ -> Triangle (xOf i) (xOf (i + 1))

-- where each of r rows starts (and, last, where they end), each row of 1 to 20 elements
rowStarts : Nat ->{IO, Exception} PrimitiveArray Nat
rowStarts r =
  use Nat * +
  a = MutablePrimitiveArray.Nats.IO.new (r + 1)
  go i at = if i > r then () else
    MutablePrimitiveArray.write a i at
    go (i + 1) (at + Nat.mod (i * 37) 20 + 1)
  go 0 0
  MutablePrimitiveArray.freeze a

results : '{IO, Exception} [Text]
results = do
  use Nat * +
  use Text ++
  n = 10000000
  x = floatsBy n xOf
  y = floatsBy n (i -> xOf (i + 12345))
  small = floatsBy 1000 xOf
  -- a million rows, of 1 to 20 elements
  starts = rowStarts 1000000
  m = PrimitiveArray.read starts 1000000
  vals = floatsBy m xOf
  cols = natsBy m (j -> Nat.mod (j * 7919) 1000000)
  v = floatsBy 1000000 (i -> xOf (i + 777))
  shapes = Loop.run (Loop.collectBoxed (Loop.map shapeOf (Loop.range 0 n)))
  -- the closed form's weights, for chunks of 65,536
  weights = floatsBy 65536 (j -> 0.01 Float.* Float.pow 0.99 (Nat.toFloat (Nat.drop 65535 j)))
  f = Float.toText
  -- (the first pipeline timed takes longer, the collector's doing: not a row)
  _ = bench "" n f do Loop.run (Loop.reduce 0.0 (Float.+) (Loop.fromArray x))
  [ bench "filter-map-sum-10M" n f do filterMapSum x,
    bench "filter-map-sum-1000" 1000 f do filterMapSum small,
    bench "dot" n f do dot x y,
    bench "min-max-sum" n (cases (a, b, c) -> f a ++ " " ++ f b ++ " " ++ f c) do minMaxSum x,
    bench "row-variance" m f do rowVariances starts vals,
    bench "csr" m f do csrTimesVector starts vals cols v,
    bench "clipped-ema" n f do clippedEma x,
    bench "ema-fold" n f do emaFold x,
    bench "ema-closed" n f do emaChunked weights x,
    bench "shapes" n f do totalArea shapes,
    bench "shapes-converted" n f do totalArea (freshCopy shapes),
    bench "count-until" n Nat.toText do countUntil 50000.0 x
  ]
```

``` ucm
scratch/main> update

scratch/main> run results
```
