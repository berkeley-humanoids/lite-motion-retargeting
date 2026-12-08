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

// Sign of orient, or 0 when the filter cannot decide.
inline int orient_filter(const double* a, const double* b, const double* c, const double* d) {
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
  return (det > err) - (-det > err);
}

inline int orient(const double* a, const double* b, const double* c, const double* d) {
  const int s = orient_filter(a, b, c, d);
  return s != 0 ? s : orient_exact(a, b, c, d);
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

// Sign of insphere, or 0 when the filter cannot decide.
inline int insphere_filter(const double* a, const double* b, const double* c, const double* d, const double* e) {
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
  return (det > err) - (-det > err);
}

typedef double v4d __attribute__((vector_size(32)));
typedef long long v4l __attribute__((vector_size(32)));

inline v4d vabs(v4d x) {
  const v4l mask = {0x7fffffffffffffffLL, 0x7fffffffffffffffLL, 0x7fffffffffffffffLL, 0x7fffffffffffffffLL};
  return (v4d)((v4l)x & mask);
}

// insphere_filter for four tetrahedra (a[l], b[l], c[l], d[l]) and one point e, lane by lane with the same
// operations, so out[l] is what insphere_filter returns.
inline void insphere_filter4(const double* const a[4], const double* const b[4], const double* const c[4],
                             const double* const d[4], const double* e, int out[4]) {
  const v4d ex = {e[0], e[0], e[0], e[0]}, ey = {e[1], e[1], e[1], e[1]}, ez = {e[2], e[2], e[2], e[2]};
  const v4d aex = (v4d){a[0][0], a[1][0], a[2][0], a[3][0]} - ex, bex = (v4d){b[0][0], b[1][0], b[2][0], b[3][0]} - ex;
  const v4d cex = (v4d){c[0][0], c[1][0], c[2][0], c[3][0]} - ex, dex = (v4d){d[0][0], d[1][0], d[2][0], d[3][0]} - ex;
  const v4d aey = (v4d){a[0][1], a[1][1], a[2][1], a[3][1]} - ey, bey = (v4d){b[0][1], b[1][1], b[2][1], b[3][1]} - ey;
  const v4d cey = (v4d){c[0][1], c[1][1], c[2][1], c[3][1]} - ey, dey = (v4d){d[0][1], d[1][1], d[2][1], d[3][1]} - ey;
  const v4d aez = (v4d){a[0][2], a[1][2], a[2][2], a[3][2]} - ez, bez = (v4d){b[0][2], b[1][2], b[2][2], b[3][2]} - ez;
  const v4d cez = (v4d){c[0][2], c[1][2], c[2][2], c[3][2]} - ez, dez = (v4d){d[0][2], d[1][2], d[2][2], d[3][2]} - ez;
  const v4d aexbey = aex * bey, bexaey = bex * aey, ab = aexbey - bexaey;
  const v4d bexcey = bex * cey, cexbey = cex * bey, bc = bexcey - cexbey;
  const v4d cexdey = cex * dey, dexcey = dex * cey, cd = cexdey - dexcey;
  const v4d dexaey = dex * aey, aexdey = aex * dey, da = dexaey - aexdey;
  const v4d aexcey = aex * cey, cexaey = cex * aey, ac = aexcey - cexaey;
  const v4d bexdey = bex * dey, dexbey = dex * bey, bd = bexdey - dexbey;
  const v4d abc = aez * bc - bez * ac + cez * ab;
  const v4d bcd = bez * cd - cez * bd + dez * bc;
  const v4d cda = cez * da + dez * ac + aez * cd;
  const v4d dab = dez * ab + aez * bd + bez * da;
  const v4d alift = aex * aex + aey * aey + aez * aez;
  const v4d blift = bex * bex + bey * bey + bez * bez;
  const v4d clift = cex * cex + cey * cey + cez * cez;
  const v4d dlift = dex * dex + dey * dey + dez * dez;
  const v4d det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd);
  const v4d az = vabs(aez), bz = vabs(bez), cz = vabs(cez), dz = vabs(dez);
  const v4d perm =
      ((vabs(cexdey) + vabs(dexcey)) * bz + (vabs(dexbey) + vabs(bexdey)) * cz +
       (vabs(bexcey) + vabs(cexbey)) * dz) * alift +
      ((vabs(dexaey) + vabs(aexdey)) * cz + (vabs(aexcey) + vabs(cexaey)) * dz +
       (vabs(cexdey) + vabs(dexcey)) * az) * blift +
      ((vabs(aexbey) + vabs(bexaey)) * dz + (vabs(bexdey) + vabs(dexbey)) * az +
       (vabs(dexaey) + vabs(aexdey)) * bz) * clift +
      ((vabs(bexcey) + vabs(cexbey)) * az + (vabs(cexaey) + vabs(aexcey)) * bz +
       (vabs(aexbey) + vabs(bexaey)) * cz) * dlift;
  const v4d err = ISP_BOUND * perm;
  const v4l pos = det > err, neg = -det > err;
  for (int l = 0; l < 4; ++l) out[l] = (pos[l] != 0) - (neg[l] != 0);
}

inline int insphere(const double* a, const double* b, const double* c, const double* d, const double* e) {
  const int s = insphere_filter(a, b, c, d, e);
  return s != 0 ? s : insphere_exact(a, b, c, d, e);
}

// Filters for the conflict tests of a fixed tetrahedron (a, b, c, d), from coefficients computed once.
// With w = e - a and lw = |w|^2, insphere(a, b, c, d, e) = c0 wx + c1 wy + c2 wz + c3 lw: the 4x4 determinant
// of the rows (b - a, |b - a|^2), (c - a, ...), (d - a, ...), (w, lw), expanded along its last row. Each
// monomial of that sum passes through at most 17 roundings, so the error is below 17 eps (1 + 34 eps) times
// the permanent, the same sum over absolute values. A hull face (a, b, c) gives orient(a, b, c, e) =
// -(n . w) with n = (b - a) x (c - a): at most 8 roundings per monomial.
constexpr double ISP_COEF_BOUND = 32.0 * EPS;
constexpr double O3D_COEF_BOUND = 16.0 * EPS;

struct Coef {
  double a[3];
  double c[4];  // finite: c0..c3; hull: n in c0..c2
  double p[4];  // permanents of c
};

inline void det3(const double r0[3], const double r1[3], const double r2[3], double& det, double& perm) {
  const double m0 = r1[1] * r2[2] - r1[2] * r2[1];
  const double m1 = r1[0] * r2[2] - r1[2] * r2[0];
  const double m2 = r1[0] * r2[1] - r1[1] * r2[0];
  det = (r0[0] * m0 - r0[1] * m1) + r0[2] * m2;
  const double p0 = std::fabs(r1[1]) * std::fabs(r2[2]) + std::fabs(r1[2]) * std::fabs(r2[1]);
  const double p1 = std::fabs(r1[0]) * std::fabs(r2[2]) + std::fabs(r1[2]) * std::fabs(r2[0]);
  const double p2 = std::fabs(r1[0]) * std::fabs(r2[1]) + std::fabs(r1[1]) * std::fabs(r2[0]);
  perm = (std::fabs(r0[0]) * p0 + std::fabs(r0[1]) * p1) + std::fabs(r0[2]) * p2;
}

inline Coef sphere_coef(const double* a, const double* b, const double* c, const double* d) {
  Coef k;
  const double B[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
  const double C[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
  const double D[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
  const double lb = (B[0] * B[0] + B[1] * B[1]) + B[2] * B[2];
  const double lc = (C[0] * C[0] + C[1] * C[1]) + C[2] * C[2];
  const double ld = (D[0] * D[0] + D[1] * D[1]) + D[2] * D[2];
  for (int k3 = 0; k3 < 3; ++k3) k.a[k3] = a[k3];
  {
    const double r0[3] = {B[1], B[2], lb}, r1[3] = {C[1], C[2], lc}, r2[3] = {D[1], D[2], ld};
    det3(r0, r1, r2, k.c[0], k.p[0]);
    k.c[0] = -k.c[0];
  }
  {
    const double r0[3] = {B[0], B[2], lb}, r1[3] = {C[0], C[2], lc}, r2[3] = {D[0], D[2], ld};
    det3(r0, r1, r2, k.c[1], k.p[1]);
  }
  {
    const double r0[3] = {B[0], B[1], lb}, r1[3] = {C[0], C[1], lc}, r2[3] = {D[0], D[1], ld};
    det3(r0, r1, r2, k.c[2], k.p[2]);
    k.c[2] = -k.c[2];
  }
  det3(B, C, D, k.c[3], k.p[3]);
  return k;
}

inline Coef plane_coef(const double* a, const double* b, const double* c) {
  Coef k;
  const double B[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
  const double C[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
  for (int k3 = 0; k3 < 3; ++k3) k.a[k3] = a[k3];
  k.c[0] = B[1] * C[2] - B[2] * C[1];
  k.c[1] = B[2] * C[0] - B[0] * C[2];
  k.c[2] = B[0] * C[1] - B[1] * C[0];
  k.p[0] = std::fabs(B[1]) * std::fabs(C[2]) + std::fabs(B[2]) * std::fabs(C[1]);
  k.p[1] = std::fabs(B[2]) * std::fabs(C[0]) + std::fabs(B[0]) * std::fabs(C[2]);
  k.p[2] = std::fabs(B[0]) * std::fabs(C[1]) + std::fabs(B[1]) * std::fabs(C[0]);
  k.c[3] = k.p[3] = 0.0;
  return k;
}

// Sign of insphere, or 0 when the filter cannot decide.
inline int insphere_filter(const Coef& k, const double* e) {
  const double wx = e[0] - k.a[0], wy = e[1] - k.a[1], wz = e[2] - k.a[2];
  const double lw = (wx * wx + wy * wy) + wz * wz;
  const double f = ((k.c[0] * wx + k.c[1] * wy) + k.c[2] * wz) + k.c[3] * lw;
  const double perm = ((k.p[0] * std::fabs(wx) + k.p[1] * std::fabs(wy)) + k.p[2] * std::fabs(wz)) + k.p[3] * lw;
  const double err = ISP_COEF_BOUND * perm;
  if (!(perm > 1e-200)) return 0;  // the bound assumes no underflow
  return (f > err) - (-f > err);
}

// Sign of orient(a, b, c, e), or 0 when the filter cannot decide.
inline int orient_filter(const Coef& k, const double* e) {
  const double wx = e[0] - k.a[0], wy = e[1] - k.a[1], wz = e[2] - k.a[2];
  const double f = (k.c[0] * wx + k.c[1] * wy) + k.c[2] * wz;
  const double perm = (k.p[0] * std::fabs(wx) + k.p[1] * std::fabs(wy)) + k.p[2] * std::fabs(wz);
  const double err = O3D_COEF_BOUND * perm;
  if (!(perm > 1e-200)) return 0;  // the bound assumes no underflow
  return (-f > err) - (f > err);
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
    int last = -1, max_vertex = -1;
    std::vector<Coef> coef;
    std::vector<unsigned char> coef_kind;  // 0: none, 1: sphere of a finite tetrahedron, 2: plane of a hull face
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
    max_vertex = -1;
    rng = RNG_SEED;  // the walk order, and so the tetrahedron order, depends on the input only
    coef = nullptr;
    coef_kind.clear();
  }

  // Also stores the filter coefficients of the live tetrahedra, for the points P.
  void save(Snapshot& s) const {
    s.tets = tets;
    s.alive = alive;
    s.free = free;
    s.last = last;
    s.max_vertex = max_vertex;
    s.coef.assign(tets.size(), Coef{});
    s.coef_kind.assign(tets.size(), 0);
    for (size_t t = 0; t < tets.size(); ++t) {
      if (!alive[t]) continue;
      const int* v = tets[t].v;
      if (v[3] == INFV) {
        s.coef[t] = plane_coef(pt(v[0]), pt(v[1]), pt(v[2]));
        s.coef_kind[t] = 2;
      } else {
        s.coef[t] = sphere_coef(pt(v[0]), pt(v[1]), pt(v[2]), pt(v[3]));
        s.coef_kind[t] = 1;
      }
    }
  }

  // pts must hold the snapshot's points at their coordinates in save(), and s must stay unchanged until the
  // next build() or restore(): the filter coefficients come from s.
  void restore(const Snapshot& s, const double* pts) {
    P = pts;
    tets = s.tets;
    alive = s.alive;
    free = s.free;
    last = s.last;
    max_vertex = s.max_vertex;
    rng = RNG_SEED;
    coef = s.coef.data();
    coef_kind = s.coef_kind;
  }

  // Triangulate the points idx[0..n-1]. Returns false on duplicate or non-finite points, or fewer than
  // four points not in one plane.
  bool build(const double* pts, const int* idx, int n) {
    reset(pts);
    if (n < 4) return false;
    for (int k = 0; k < n; ++k) {
      if (!is_finite(idx[k])) return false;
      max_vertex = std::max(max_vertex, idx[k]);
    }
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
    max_vertex = std::max(max_vertex, p);
    coplanar_hull = false;
    int t0 = locate(p);
    if (t0 < 0 || !conflict(t0, p)) {
      t0 = -1;
      for (int t = 0; t < (int)tets.size() && t0 < 0; ++t)
        if (alive[t] && conflict(t, p)) t0 = t;
      if (t0 < 0) return false;
    }
    if (mark.size() < tets.size()) mark.resize(tets.size(), 0);
    if (++epoch >= 0x3fffffffu) {  // keep 4 * epoch + 3 in 32 bits
      std::fill(mark.begin(), mark.end(), 0u);
      epoch = 1;
    }
    // mark: 4 epoch + 0 in the cavity, + 1 outside, + 2 or + 3 tested in or out but not reached yet.
    const uint32_t in = 4 * epoch, out = in + 1, tested_in = in + 2, tested_out = in + 3;
    // The cavity, breadth first, one level at a time. All untested neighbours of a level are tested before the
    // level is walked: a test result does not depend on the order, and the walk marks and appends in the
    // order of a plain breadth-first search. Once tet t is walked, all its neighbours are marked, so its
    // boundary faces come out in the order (cavity position, slot).
    cavity.clear();
    bnd.clear();
    cavity.push_back(t0);
    mark[t0] = in;
    for (size_t i = 0; i < cavity.size();) {
      const size_t end = cavity.size();
      batch.resize(4 * (end - i));
      int nbatch = 0;
      for (size_t c = i; c < end; ++c) {
        const int* nbs = tets[cavity[c]].n;
        for (int k = 0; k < 4; ++k) {
          const int nb = nbs[k];
          const uint32_t mk = mark[nb];
          const bool fresh = (mk >> 2) != epoch;
          batch[nbatch] = nb;
          nbatch += fresh;
          mark[nb] = fresh ? tested_in : mk;
        }
      }
      batch.resize(nbatch);
      test_batch(p, tested_in, tested_out);
      size_t ncav = cavity.size(), nbnd = bnd.size();
      cavity.resize(ncav + 4 * (end - i));
      bnd.resize(nbnd + 4 * (end - i));
      for (; i < end; ++i) {
        const int t = cavity[i];
        const int* nbs = tets[t].n;
        for (int k = 0; k < 4; ++k) {
          const int nb = nbs[k];
          const uint32_t mk = mark[nb];
          // tested_in -> in, tested_out -> out: clear bit 1
          mark[nb] = mk & ~((uint32_t)((mk >> 2) == epoch) << 1);
          cavity[ncav] = nb;
          ncav += mk == tested_in;
        }
        for (int k = 0; k < 4; ++k) {
          bnd[nbnd] = Face{t, k, nbs[k]};
          nbnd += mark[nbs[k]] == out;
        }
      }
      cavity.resize(ncav);
      bnd.resize(nbnd);
    }
    // One new tetrahedron per boundary face of the cavity: the face and p. With exact conflict tests a new
    // tetrahedron can be flat only when p lies in the plane of a hull face, so only then check orientations.
    newt.resize(bnd.size());
    for (size_t b = 0; b < bnd.size(); ++b) {
      const Face f = bnd[b];
      Tet nt = tets[f.t];
      nt.v[f.k] = p;
      nt.n[0] = nt.n[1] = nt.n[2] = nt.n[3] = -1;
      nt.n[f.k] = f.nb;
      if (coplanar_hull && nt.v[3] != INFV && orient(pt(nt.v[0]), pt(nt.v[1]), pt(nt.v[2]), pt(nt.v[3])) <= 0)
        return false;
      const int id = alloc(nt);
      int* on = tets[f.nb].n;  // exactly one face of nb meets t
      on[(on[1] == f.t) + 2 * (on[2] == f.t) + 3 * (on[3] == f.t)] = id;
      newt[b] = id;
    }
    // Link the new tetrahedra to each other. Face j of the new tetrahedron on boundary face (t, k) holds p and
    // the edge {a, w} = t minus {v[j], v[k]}, an edge of the cavity boundary. Exactly two new faces hold each
    // such edge: the first one waits in a list, the second one takes it out, so all lists end empty.
    if ((int)vhead.size() <= max_vertex) vhead.resize(max_vertex + 1, -1);
    pool.clear();
    for (size_t b = 0; b < bnd.size(); ++b) {
      const int id = newt[b], k = bnd[b].k;
      for (int j = 0; j < 4; ++j) {
        if (j == k) continue;
        const int* v = tets[id].v;
        int a = v[OTHER[j][k][0]], w = v[OTHER[j][k][1]];
        if (a > w) std::swap(a, w);
        // The list of the larger vertex: the vertex at infinity, the smallest, is on many edges.
        int* link = &vhead[w];
        while (*link >= 0 && pool[*link].a != a) link = &pool[*link].next;
        if (*link >= 0) {
          const Edge e = pool[*link];
          *link = e.next;
          tets[id].n[j] = e.tet;
          tets[e.tet].n[e.slot] = id;
        } else {
          pool.push_back(Edge{a, id, j, vhead[w]});
          vhead[w] = (int)pool.size() - 1;
        }
      }
    }
    for (int id : newt)
      for (int j = 0; j < 4; ++j)
        if (tets[id].n[j] < 0) {
          std::fill(vhead.begin(), vhead.end(), -1);
          return false;
        }
    for (int t : cavity) {
      alive[t] = 0;
      free.push_back(t);
    }
    last = newt.back();
    return true;
  }

 private:
  struct Edge {
    int a, tet, slot, next;  // edge {a, w} with a < w, in the list of w
  };
  struct Face {
    int t, k, nb;
  };
  // OTHER[j][k]: the two slots other than j and k
  static constexpr int OTHER[4][4][2] = {{{-1, -1}, {2, 3}, {1, 3}, {1, 2}},
                                         {{2, 3}, {-1, -1}, {0, 3}, {0, 2}},
                                         {{1, 3}, {0, 3}, {-1, -1}, {0, 1}},
                                         {{1, 2}, {0, 2}, {0, 1}, {-1, -1}}};
  std::vector<uint32_t> mark;
  std::vector<int> cavity, newt, batch, spheres;
  std::vector<Face> bnd;
  std::vector<int> vhead;  // vhead[w]: the first waiting edge {a, w}, a < w, in pool, or -1
  std::vector<Edge> pool;
  int max_vertex = -1;
  const Coef* coef = nullptr;  // of the restored snapshot
  std::vector<unsigned char> coef_kind;
  mutable bool coplanar_hull = false;
  uint32_t epoch = 0;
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
      if (id < (int)coef_kind.size()) coef_kind[id] = 0;
      return id;
    }
    tets.push_back(t);
    alive.push_back(1);
    return (int)tets.size() - 1;
  }

  // mark[t] = tested_in or tested_out for each t in batch, by conflict(t, p).
  void test_batch(int p, uint32_t tested_in, uint32_t tested_out) {
    const double* x = pt(p);
    spheres.clear();
    for (int t : batch) {
      int s;
      if (t < (int)coef_kind.size() && coef_kind[t]) {
        s = coef_kind[t] == 1 ? insphere_filter(coef[t], x) : orient_filter(coef[t], x);
      } else if (tets[t].v[3] == INFV) {
        s = orient_filter(pt(tets[t].v[0]), pt(tets[t].v[1]), pt(tets[t].v[2]), x);
      } else {
        spheres.push_back(t);
        continue;
      }
      const bool hit = s != 0 ? s > 0 : conflict(t, p);
      mark[t] = hit ? tested_in : tested_out;
    }
    const int ns = (int)spheres.size();
    for (int q = 0; q < ns; q += 4) {
      const double *a[4], *b[4], *c[4], *d[4];
      for (int l = 0; l < 4; ++l) {
        const int* v = tets[spheres[std::min(q + l, ns - 1)]].v;
        a[l] = pt(v[0]);
        b[l] = pt(v[1]);
        c[l] = pt(v[2]);
        d[l] = pt(v[3]);
      }
      int res[4];
      insphere_filter4(a, b, c, d, x, res);
      for (int l = 0; l < 4 && q + l < ns; ++l) {
        const int t = spheres[q + l];
        const bool hit = res[l] != 0 ? res[l] > 0 : conflict(t, p);
        mark[t] = hit ? tested_in : tested_out;
      }
    }
  }

  bool conflict(int id, int p) const {
    const Tet& t = tets[id];
    const double* x = pt(p);
    if (id < (int)coef_kind.size() && coef_kind[id]) {
      const int s = coef_kind[id] == 1 ? insphere_filter(coef[id], x) : orient_filter(coef[id], x);
      if (s != 0) return s > 0;
    }
    if (t.v[3] == INFV) {
      const double *a = pt(t.v[0]), *b = pt(t.v[1]), *c = pt(t.v[2]);
      const int o = orient(a, b, c, x);
      if (o != 0) return o > 0;
      coplanar_hull = true;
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
