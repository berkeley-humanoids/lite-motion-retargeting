// 3D Delaunay tetrahedralization: Bowyer-Watson insertion with a vertex at infinity and a visibility walk.
// The predicates are exact: a floating-point filter, then expansion arithmetic (J. R. Shewchuk, "Adaptive
// Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates", 1997). A point exactly on a
// circumsphere is not in conflict, so ties give one of the valid Delaunay results. Duplicate and non-finite
// points make build() and insert() return false.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace dt {

// Exact expansion arithmetic. An expansion holds nonoverlapping components in increasing magnitude.

using Exp = std::vector<double>;

inline void two_sum(double a, double b, double& x, double& y) {
  x = a + b;
  const double bv = x - a, av = x - bv;
  y = (a - av) + (b - bv);
}

inline void two_prod(double a, double b, double& x, double& y) {
  x = a * b;
  y = std::fma(a, b, -x);
}

inline Exp grow(const Exp& e, double b) {  // Shewchuk's grow_expansion_zeroelim
  Exp h;
  h.reserve(e.size() + 1);
  double q = b;
  for (double c : e) {
    double s, t;
    two_sum(q, c, s, t);
    if (t != 0.0) h.push_back(t);
    q = s;
  }
  if (q != 0.0 || h.empty()) h.push_back(q);
  return h;
}

inline Exp add(const Exp& e, const Exp& f) {
  Exp h = e;
  for (double c : f) h = grow(h, c);
  return h;
}

inline Exp neg(Exp e) {
  for (double& c : e) c = -c;
  return e;
}

inline Exp sub(const Exp& e, const Exp& f) { return add(e, neg(f)); }

inline Exp scale(const Exp& e, double b) {  // Shewchuk's scale_expansion_zeroelim
  Exp h;
  h.reserve(2 * e.size());
  double q, t;
  two_prod(e[0], b, q, t);
  if (t != 0.0) h.push_back(t);
  for (size_t i = 1; i < e.size(); ++i) {
    double p1, p0, s, u;
    two_prod(e[i], b, p1, p0);
    two_sum(q, p0, s, u);
    if (u != 0.0) h.push_back(u);
    two_sum(p1, s, q, u);
    if (u != 0.0) h.push_back(u);
  }
  if (q != 0.0 || h.empty()) h.push_back(q);
  return h;
}

inline Exp mul(const Exp& e, const Exp& f) {
  Exp r = scale(e, f[0]);
  for (size_t i = 1; i < f.size(); ++i) r = add(r, scale(e, f[i]));
  return r;
}

inline Exp diff(double a, double b) {
  double x, y;
  two_sum(a, -b, x, y);
  Exp h;
  if (y != 0.0) h.push_back(y);
  if (x != 0.0 || h.empty()) h.push_back(x);
  return h;
}

inline int sign(const Exp& e) { return (e.back() > 0.0) - (e.back() < 0.0); }

// Predicates, with the conventions of Shewchuk
// orient(a, b, c, d) > 0: d lies below the plane of a, b, c, where a, b, c appear counterclockwise
// seen from above. insphere(a, b, c, d, e) > 0: e lies inside the sphere through a, b, c, d, for
// orient(a, b, c, d) > 0.

constexpr double EPS = 1.1102230246251565e-16;  // 2^-53
constexpr double O3D_BOUND = (7.0 + 56.0 * EPS) * EPS;
constexpr double ISP_BOUND = (16.0 + 224.0 * EPS) * EPS;

inline int orient_exact(const double* a, const double* b, const double* c, const double* d) {
  const Exp adx = diff(a[0], d[0]), bdx = diff(b[0], d[0]), cdx = diff(c[0], d[0]);
  const Exp ady = diff(a[1], d[1]), bdy = diff(b[1], d[1]), cdy = diff(c[1], d[1]);
  const Exp adz = diff(a[2], d[2]), bdz = diff(b[2], d[2]), cdz = diff(c[2], d[2]);
  const Exp t1 = mul(adz, sub(mul(bdx, cdy), mul(cdx, bdy)));
  const Exp t2 = mul(bdz, sub(mul(cdx, ady), mul(adx, cdy)));
  const Exp t3 = mul(cdz, sub(mul(adx, bdy), mul(bdx, ady)));
  return sign(add(add(t1, t2), t3));
}

inline int orient(const double* a, const double* b, const double* c, const double* d) {
  const double adx = a[0] - d[0], bdx = b[0] - d[0], cdx = c[0] - d[0];
  const double ady = a[1] - d[1], bdy = b[1] - d[1], cdy = c[1] - d[1];
  const double adz = a[2] - d[2], bdz = b[2] - d[2], cdz = c[2] - d[2];
  const double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
  const double cdxady = cdx * ady, adxcdy = adx * cdy;
  const double adxbdy = adx * bdy, bdxady = bdx * ady;
  const double det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);
  const double perm = (std::fabs(bdxcdy) + std::fabs(cdxbdy)) * std::fabs(adz) +
                      (std::fabs(cdxady) + std::fabs(adxcdy)) * std::fabs(bdz) +
                      (std::fabs(adxbdy) + std::fabs(bdxady)) * std::fabs(cdz);
  const double err = O3D_BOUND * perm;
  if (det > err) return 1;
  if (-det > err) return -1;
  return orient_exact(a, b, c, d);
}

inline int insphere_exact(const double* a, const double* b, const double* c, const double* d, const double* e) {
  const Exp aex = diff(a[0], e[0]), bex = diff(b[0], e[0]), cex = diff(c[0], e[0]), dex = diff(d[0], e[0]);
  const Exp aey = diff(a[1], e[1]), bey = diff(b[1], e[1]), cey = diff(c[1], e[1]), dey = diff(d[1], e[1]);
  const Exp aez = diff(a[2], e[2]), bez = diff(b[2], e[2]), cez = diff(c[2], e[2]), dez = diff(d[2], e[2]);
  const Exp ab = sub(mul(aex, bey), mul(bex, aey));
  const Exp bc = sub(mul(bex, cey), mul(cex, bey));
  const Exp cd = sub(mul(cex, dey), mul(dex, cey));
  const Exp da = sub(mul(dex, aey), mul(aex, dey));
  const Exp ac = sub(mul(aex, cey), mul(cex, aey));
  const Exp bd = sub(mul(bex, dey), mul(dex, bey));
  const Exp abc = add(sub(mul(aez, bc), mul(bez, ac)), mul(cez, ab));
  const Exp bcd = add(sub(mul(bez, cd), mul(cez, bd)), mul(dez, bc));
  const Exp cda = add(add(mul(cez, da), mul(dez, ac)), mul(aez, cd));
  const Exp dab = add(add(mul(dez, ab), mul(aez, bd)), mul(bez, da));
  const Exp alift = add(add(mul(aex, aex), mul(aey, aey)), mul(aez, aez));
  const Exp blift = add(add(mul(bex, bex), mul(bey, bey)), mul(bez, bez));
  const Exp clift = add(add(mul(cex, cex), mul(cey, cey)), mul(cez, cez));
  const Exp dlift = add(add(mul(dex, dex), mul(dey, dey)), mul(dez, dez));
  return sign(add(sub(mul(dlift, abc), mul(clift, dab)), sub(mul(blift, cda), mul(alift, bcd))));
}

inline int insphere(const double* a, const double* b, const double* c, const double* d, const double* e) {
  const double aex = a[0] - e[0], bex = b[0] - e[0], cex = c[0] - e[0], dex = d[0] - e[0];
  const double aey = a[1] - e[1], bey = b[1] - e[1], cey = c[1] - e[1], dey = d[1] - e[1];
  const double aez = a[2] - e[2], bez = b[2] - e[2], cez = c[2] - e[2], dez = d[2] - e[2];
  const double aexbey = aex * bey, bexaey = bex * aey, ab = aexbey - bexaey;
  const double bexcey = bex * cey, cexbey = cex * bey, bc = bexcey - cexbey;
  const double cexdey = cex * dey, dexcey = dex * cey, cd = cexdey - dexcey;
  const double dexaey = dex * aey, aexdey = aex * dey, da = dexaey - aexdey;
  const double aexcey = aex * cey, cexaey = cex * aey, ac = aexcey - cexaey;
  const double bexdey = bex * dey, dexbey = dex * bey, bd = bexdey - dexbey;
  const double abc = aez * bc - bez * ac + cez * ab;
  const double bcd = bez * cd - cez * bd + dez * bc;
  const double cda = cez * da + dez * ac + aez * cd;
  const double dab = dez * ab + aez * bd + bez * da;
  const double alift = aex * aex + aey * aey + aez * aez;
  const double blift = bex * bex + bey * bey + bez * bez;
  const double clift = cex * cex + cey * cey + cez * cez;
  const double dlift = dex * dex + dey * dey + dez * dez;
  const double det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd);
  const double az = std::fabs(aez), bz = std::fabs(bez), cz = std::fabs(cez), dz = std::fabs(dez);
  const double perm =
      ((std::fabs(cexdey) + std::fabs(dexcey)) * bz + (std::fabs(dexbey) + std::fabs(bexdey)) * cz +
       (std::fabs(bexcey) + std::fabs(cexbey)) * dz) * alift +
      ((std::fabs(dexaey) + std::fabs(aexdey)) * cz + (std::fabs(aexcey) + std::fabs(cexaey)) * dz +
       (std::fabs(cexdey) + std::fabs(dexcey)) * az) * blift +
      ((std::fabs(aexbey) + std::fabs(bexaey)) * dz + (std::fabs(bexdey) + std::fabs(dexbey)) * az +
       (std::fabs(dexaey) + std::fabs(aexdey)) * bz) * clift +
      ((std::fabs(bexcey) + std::fabs(cexbey)) * az + (std::fabs(cexaey) + std::fabs(aexcey)) * bz +
       (std::fabs(aexbey) + std::fabs(bexaey)) * cz) * dlift;
  const double err = ISP_BOUND * perm;
  if (det > err) return 1;
  if (-det > err) return -1;
  return insphere_exact(a, b, c, d, e);
}

// Triangulation

constexpr int INFV = -1;  // the vertex at infinity; always in slot 3 of a hull tetrahedron

struct Tet {
  int v[4];  // finite: orient(v0, v1, v2, v3) > 0; hull: v3 = INFV, the inside is on the side where orient(v0, v1, v2, x) < 0
  int n[4];  // n[k]: the neighbor across the face opposite v[k]
};

class Triangulation {
 public:
  struct Snapshot {
    std::vector<Tet> tets;
    std::vector<unsigned char> alive;
    std::vector<int> free;
    int last = -1;
  };

  const double* P = nullptr;  // point coordinates, 3 per point; insert() takes indices into it
  std::vector<Tet> tets;
  std::vector<unsigned char> alive;
  std::vector<int> free;
  int last = -1;

  void reset(const double* pts) {
    P = pts;
    tets.clear();
    alive.clear();
    free.clear();
    last = -1;
    rng = RNG_SEED;  // the walk order, and so the tetrahedron order, depends on the input only
  }

  void save(Snapshot& s) const {
    s.tets = tets;
    s.alive = alive;
    s.free = free;
    s.last = last;
  }

  void restore(const Snapshot& s, const double* pts) {
    P = pts;
    tets = s.tets;
    alive = s.alive;
    free = s.free;
    last = s.last;
    rng = RNG_SEED;
  }

  // Triangulate the points idx[0..n-1]. Returns false on duplicate or non-finite points, or fewer than
  // four points not in one plane.
  bool build(const double* pts, const int* idx, int n) {
    reset(pts);
    if (n < 4) return false;
    for (int k = 0; k < n; ++k)
      if (!is_finite(idx[k])) return false;
    int i2 = -1, i3 = -1;
    for (int a = 2; a < n && i3 < 0; ++a)
      for (int b = a + 1; b < n; ++b)
        if (orient(pt(idx[0]), pt(idx[1]), pt(idx[a]), pt(idx[b])) != 0) {
          i2 = a;
          i3 = b;
          break;
        }
    if (i3 < 0 || !start(idx[0], idx[1], idx[i2], idx[i3])) return false;
    for (int k = 2; k < n; ++k)
      if (k != i2 && k != i3 && !insert(idx[k])) return false;
    return true;
  }

  // Writes 4 vertex indices per finite tetrahedron and returns the count.
  int finite_tets(std::vector<int>& out) const {
    out.clear();
    for (size_t t = 0; t < tets.size(); ++t)
      if (alive[t] && tets[t].v[3] != INFV) out.insert(out.end(), tets[t].v, tets[t].v + 4);
    return (int)out.size() / 4;
  }

  bool insert(int p) {
    // A NaN or infinite coordinate makes the exact predicates grow without bound.
    if (!is_finite(p)) return false;
    int t0 = locate(p);
    if (t0 < 0 || !conflict(tets[t0], p)) {
      t0 = -1;
      for (int t = 0; t < (int)tets.size() && t0 < 0; ++t)
        if (alive[t] && conflict(tets[t], p)) t0 = t;
      if (t0 < 0) return false;
    }
    if (in_cav.size() < tets.size()) {
      in_cav.resize(tets.size(), 0);
      out_cav.resize(tets.size(), 0);
    }
    ++stamp;
    cavity.clear();
    cavity.push_back(t0);
    in_cav[t0] = stamp;
    for (size_t i = 0; i < cavity.size(); ++i) {
      for (int k = 0; k < 4; ++k) {
        const int nb = tets[cavity[i]].n[k];
        if (in_cav[nb] == stamp || out_cav[nb] == stamp) continue;
        if (conflict(tets[nb], p)) {
          in_cav[nb] = stamp;
          cavity.push_back(nb);
        } else {
          out_cav[nb] = stamp;
        }
      }
    }
    // One new tetrahedron per boundary face of the cavity: the face and p.
    newt.clear();
    newk.clear();
    for (int t : cavity) {
      for (int k = 0; k < 4; ++k) {
        const int nb = tets[t].n[k];
        if (in_cav[nb] == stamp) continue;
        Tet nt = tets[t];
        nt.v[k] = p;
        nt.n[0] = nt.n[1] = nt.n[2] = nt.n[3] = -1;
        nt.n[k] = nb;
        if (nt.v[3] != INFV && orient(pt(nt.v[0]), pt(nt.v[1]), pt(nt.v[2]), pt(nt.v[3])) <= 0) return false;
        const int id = alloc(nt);
        Tet& o = tets[nb];
        for (int j = 0; j < 4; ++j)
          if (o.n[j] == t) {
            o.n[j] = id;
            break;
          }
        newt.push_back(id);
        newk.push_back(k);
      }
    }
    // Link the new tetrahedra to each other: the face opposite slot j of a new tetrahedron holds p
    // and one edge of the cavity boundary; the two tetrahedra with that edge share the face.
    const size_t need = 8 * newt.size() + 16;
    size_t cap = hkey.size();
    if (cap < need) {
      cap = 64;
      while (cap < need) cap *= 2;
      hkey.assign(cap, 0);
      hval.assign(cap, 0);
      hstamp.assign(cap, 0);
    }
    ++hcur;
    const size_t mask = cap - 1;
    for (size_t i = 0; i < newt.size(); ++i) {
      const int id = newt[i], k = newk[i];
      for (int j = 0; j < 4; ++j) {
        if (j == k) continue;
        int e[2], m = 0;
        for (int s = 0; s < 4; ++s)
          if (s != j && s != k) e[m++] = tets[id].v[s];
        if (e[0] > e[1]) std::swap(e[0], e[1]);
        const uint64_t key = ((uint64_t)(uint32_t)(e[0] + 1) << 32) | (uint32_t)(e[1] + 1);
        size_t h = (size_t)((key * 0x9E3779B97F4A7C15ULL) >> 20) & mask;
        while (hstamp[h] == hcur && hkey[h] != key) h = (h + 1) & mask;
        if (hstamp[h] == hcur) {
          const int other = hval[h] >> 2, slot = hval[h] & 3;
          tets[id].n[j] = other;
          tets[other].n[slot] = id;
        } else {
          hstamp[h] = hcur;
          hkey[h] = key;
          hval[h] = (id << 2) | j;
        }
      }
    }
    for (int id : newt)
      for (int j = 0; j < 4; ++j)
        if (tets[id].n[j] < 0) return false;
    for (int t : cavity) {
      alive[t] = 0;
      free.push_back(t);
    }
    last = newt.back();
    return true;
  }

 private:
  // 64-bit: a cached solver inserts more than 2^31 points.
  std::vector<long long> in_cav, out_cav, hstamp;
  std::vector<int> cavity, newt, newk;
  long long stamp = 0;
  std::vector<uint64_t> hkey;
  std::vector<int> hval;
  long long hcur = 0;
  static constexpr uint32_t RNG_SEED = 2463534242u;
  uint32_t rng = RNG_SEED;

  const double* pt(int i) const { return P + 3 * i; }
  bool is_finite(int i) const { return std::isfinite(P[3 * i]) && std::isfinite(P[3 * i + 1]) && std::isfinite(P[3 * i + 2]); }

  int alloc(const Tet& t) {
    if (!free.empty()) {
      const int id = free.back();
      free.pop_back();
      tets[id] = t;
      alive[id] = 1;
      return id;
    }
    tets.push_back(t);
    alive.push_back(1);
    return (int)tets.size() - 1;
  }

  bool conflict(const Tet& t, int p) const {
    const double* x = pt(p);
    if (t.v[3] == INFV) {
      const double *a = pt(t.v[0]), *b = pt(t.v[1]), *c = pt(t.v[2]);
      const int o = orient(a, b, c, x);
      if (o != 0) return o > 0;
      // p in the plane of the hull face: in conflict when strictly inside its circumcircle, i.e.
      // inside any sphere through a, b, c (here the one through a point q off the plane).
      const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
      const double v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
      const double q[3] = {a[0] - (u[1] * v[2] - u[2] * v[1]), a[1] - (u[2] * v[0] - u[0] * v[2]),
                           a[2] - (u[0] * v[1] - u[1] * v[0])};
      const int oq = orient(a, b, c, q);
      return oq != 0 && insphere(a, b, c, q, x) * oq > 0;
    }
    return insphere(pt(t.v[0]), pt(t.v[1]), pt(t.v[2]), pt(t.v[3]), x) > 0;
  }

  int locate(int p) {
    int t = last;
    if (t < 0 || !alive[t]) {
      t = -1;
      for (int s = 0; s < (int)tets.size() && t < 0; ++s)
        if (alive[s]) t = s;
      if (t < 0) return -1;
    }
    if (tets[t].v[3] == INFV) t = tets[t].n[3];
    const double* x = pt(p);
    const int limit = 4 * (int)tets.size() + 16;
    for (int step = 0; step < limit; ++step) {
      const Tet& c = tets[t];
      if (c.v[3] == INFV) return t;  // entered through its hull face: p lies outside that face
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      const int k0 = rng & 3;
      int next = -1;
      for (int i = 0; i < 4 && next < 0; ++i) {
        const int k = (k0 + i) & 3;
        const double* q[4] = {pt(c.v[0]), pt(c.v[1]), pt(c.v[2]), pt(c.v[3])};
        q[k] = x;
        if (orient(q[0], q[1], q[2], q[3]) < 0) next = c.n[k];
      }
      if (next < 0) return t;  // p lies in t or on its boundary
      t = next;
    }
    return -1;
  }

  bool start(int a, int b, int c, int d) {
    const int o = orient(pt(a), pt(b), pt(c), pt(d));
    if (o == 0) return false;
    if (o < 0) std::swap(a, b);
    int ids[5];
    ids[0] = alloc(Tet{{a, b, c, d}, {-1, -1, -1, -1}});
    for (int k = 0; k < 4; ++k) {
      int w[4] = {a, b, c, d};
      w[k] = INFV;
      std::swap(w[(k + 1) & 3], w[(k + 2) & 3]);  // odd permutation: the vertex at infinity lies outside face k
      if (k != 3) {  // move it to slot 3 with an even permutation
        std::swap(w[k], w[3]);
        int r[2], m = 0;
        for (int s = 0; s < 3; ++s)
          if (s != k) r[m++] = s;
        std::swap(w[r[0]], w[r[1]]);
      }
      ids[k + 1] = alloc(Tet{{w[0], w[1], w[2], w[3]}, {-1, -1, -1, -1}});
    }
    for (int i = 0; i < 5; ++i)
      for (int j = i + 1; j < 5; ++j)
        for (int fi = 0; fi < 4; ++fi)
          for (int fj = 0; fj < 4; ++fj) {
            int x[3], y[3], m = 0, l = 0;
            for (int s = 0; s < 4; ++s) {
              if (s != fi) x[m++] = tets[ids[i]].v[s];
              if (s != fj) y[l++] = tets[ids[j]].v[s];
            }
            std::sort(x, x + 3);
            std::sort(y, y + 3);
            if (x[0] == y[0] && x[1] == y[1] && x[2] == y[2]) {
              tets[ids[i]].n[fi] = ids[j];
              tets[ids[j]].n[fj] = ids[i];
            }
          }
    last = ids[0];
    return true;
  }
};

}  // namespace dt
