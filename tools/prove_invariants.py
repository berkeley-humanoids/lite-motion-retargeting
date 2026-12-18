from z3 import And, Ints, Not, Or, Reals, Solver, ToInt, unsat


def prove(name, assumptions, conclusion):
  solver = Solver()
  solver.add(assumptions, Not(conclusion))
  result = solver.check()
  if result != unsat:
    raise AssertionError(f"{name}: {result} {solver.model() if str(result) == 'sat' else ''}")
  print(f"proved {name}")


a, b = Reals("a b")
i, n = Ints("i n")
epsilon = 1 / (10**9)
first, last = -ToInt(-a + epsilon), ToInt(b + epsilon)
prove("inclusive step bounds", a <= b, And(first <= i, i <= last) == And(a - epsilon <= i, i <= b + epsilon))

lo, hi = Ints("lo hi")
trial = And(lo <= i, i < hi)
reset = Or(i < lo, hi <= i)
prove("trial and reset partition", And(0 <= lo, lo <= hi, hi <= n, 0 <= i, i < n), trial == Not(reset))

h, length, z, r, d = Reals("h length z r d")
geometry = And(h >= 0, length > 0, r >= 0, r * r == length * length - h, z >= r)
prove("drop reaches the outer sphere", geometry, h + (z - (z - r)) ** 2 == length**2)
prove("no smaller nonnegative drop reaches", And(geometry, d >= 0, d < z - r), h + (z - d) ** 2 > length**2)

w, x, y, z, p, q, r, s = Reals("w x y z p q r s")
scalar = w * p - x * (-q) - y * (-r) - z * (-s)
dot = w * p + x * q + y * r + z * s
prove("relative rotation scalar", True, And(scalar == dot, scalar**2 == (-dot) ** 2))
