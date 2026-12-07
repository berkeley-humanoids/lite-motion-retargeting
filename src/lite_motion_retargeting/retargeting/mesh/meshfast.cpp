// The per-frame SQP of holosoma's InteractionMeshRetargeter (Apache-2.0), with end-effector rotation goals and a
// swing-foot height term.

#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "delaunay.h"

namespace {

constexpr int NA = 41;  // dqa: base position 3, base quaternion 4, joints 34
constexpr int NMAX = NA + 2;  // dqa and one slack per swinging foot
constexpr int NKP = 19;
constexpr int QMAX = 512;
constexpr double INF = std::numeric_limits<double>::infinity();

inline double dot(const double* a, const double* b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

enum Status { OK, INFEASIBLE, FAILED };

// Inequality rows a^T x >= b. A bound row has a = sgn * e_var. A dense row has var -1 and a at a[off].
struct Rows {
  int n = 0;
  std::vector<int> var;
  std::vector<double> sgn;
  std::vector<int> off;
  std::vector<double> b, a;

  void clear(int n_) {
    n = n_;
    var.clear(); sgn.clear(); off.clear(); b.clear(); a.clear();
  }
  int size() const { return (int)b.size(); }
  void bound(int i, double s, double bb) {
    var.push_back(i); sgn.push_back(s); off.push_back(-1); b.push_back(bb);
  }
  double* dense(double bb) {
    var.push_back(-1); sgn.push_back(0.0); off.push_back((int)a.size()); b.push_back(bb);
    a.resize(a.size() + n, 0.0);
    return a.data() + off.back();
  }
  double value(int i, const double* x) const {
    return var[i] >= 0 ? sgn[i] * x[var[i]] : dot(a.data() + off[i], x, n);
  }
};

// Goldfarb-Idnani dual active-set method for min 1/2 x^T G x + g^T x subject to Rows, G positive definite.
// J[k] is column k of L^-T with G = L L^T, and R is the triangular factor of the active set.
struct GI {
  int n = 0, q = 0;
  double J[NMAX][NMAX], R[NMAX][NMAX], u[NMAX + 1], d[NMAX], z[NMAX], r[NMAX], x[NMAX];
  int act[NMAX];
  std::vector<char> active;

  bool factor(const double* G, int n_) {
    n = n_;
    double L[NMAX][NMAX];
    for (int j = 0; j < n; ++j) {
      double s = G[j * n + j];
      for (int k = 0; k < j; ++k) s -= L[j][k] * L[j][k];
      if (!(s > 0.0)) return false;
      L[j][j] = std::sqrt(s);
      for (int i = j + 1; i < n; ++i) {
        double t = G[i * n + j];
        for (int k = 0; k < j; ++k) t -= L[i][k] * L[j][k];
        L[i][j] = t / L[j][j];
      }
    }
    for (int k = 0; k < n; ++k) std::memset(J[k], 0, sizeof(double) * n);
    for (int j = 0; j < n; ++j) {
      J[j][j] = 1.0 / L[j][j];
      for (int i = j + 1; i < n; ++i) {
        double s = 0.0;
        for (int k = j; k < i; ++k) s += L[i][k] * J[k][j];
        J[i][j] = -s / L[i][i];
      }
    }
    return true;
  }

  void normal_times_J(const Rows& c, int p) {
    if (c.var[p] >= 0) {
      const int v = c.var[p];
      const double s = c.sgn[p];
      for (int k = 0; k < n; ++k) d[k] = s * J[k][v];
    } else {
      const double* a = c.a.data() + c.off[p];
      for (int k = 0; k < n; ++k) d[k] = dot(J[k], a, n);
    }
  }

  void add(int p, double up) {  // needs d = J^T a_p
    for (int j = n - 1; j > q; --j) {
      const double a = d[j - 1], b = d[j];
      if (b == 0.0) continue;
      const double h = std::hypot(a, b), c = a / h, s = b / h;
      d[j - 1] = h;
      d[j] = 0.0;
      double* J0 = J[j - 1];
      double* J1 = J[j];
      for (int i = 0; i < n; ++i) {
        const double t0 = J0[i], t1 = J1[i];
        J0[i] = c * t0 + s * t1;
        J1[i] = -s * t0 + c * t1;
      }
    }
    for (int i = 0; i <= q; ++i) R[q][i] = d[i];
    act[q] = p;
    u[q] = up;
    active[p] = 1;
    ++q;
  }

  void drop(int l) {
    active[act[l]] = 0;
    for (int k = l; k < q - 1; ++k) {
      std::memcpy(R[k], R[k + 1], sizeof(double) * (k + 2));
      act[k] = act[k + 1];
      u[k] = u[k + 1];
    }
    --q;
    for (int k = l; k < q; ++k) {
      const double a = R[k][k], b = R[k][k + 1];
      if (b == 0.0) continue;
      const double h = std::hypot(a, b), c = a / h, s = b / h;
      for (int col = k; col < q; ++col) {
        const double t0 = R[col][k], t1 = R[col][k + 1];
        R[col][k] = c * t0 + s * t1;
        R[col][k + 1] = -s * t0 + c * t1;
      }
      double* J0 = J[k];
      double* J1 = J[k + 1];
      for (int i = 0; i < n; ++i) {
        const double t0 = J0[i], t1 = J1[i];
        J0[i] = c * t0 + s * t1;
        J1[i] = -s * t0 + c * t1;
      }
    }
  }

  Status solve(const double* g, const Rows& c) {
    constexpr double feas_tol = 1e-12;
    const int m = c.size();
    active.assign(m, 0);
    q = 0;
    for (int k = 0; k < n; ++k) d[k] = dot(J[k], g, n);
    for (int i = 0; i < n; ++i) x[i] = 0.0;
    for (int k = 0; k < n; ++k)
      for (int i = 0; i < n; ++i) x[i] -= d[k] * J[k][i];
    const int maxit = 10 * (n + m) + 100;
    int iters = 0;
    for (;;) {
      int p = -1;
      double sp = -feas_tol;
      for (int i = 0; i < m; ++i) {
        if (active[i]) continue;
        const double s = c.value(i, x) - c.b[i];
        if (s < sp) { sp = s; p = i; }
      }
      if (p < 0) return OK;
      double up = 0.0;
      for (;;) {
        if (++iters > maxit) return FAILED;
        normal_times_J(c, p);
        double zn = 0.0, dn = 0.0;
        for (int k = 0; k < n; ++k) dn += d[k] * d[k];
        for (int k = q; k < n; ++k) zn += d[k] * d[k];
        for (int i = 0; i < n; ++i) z[i] = 0.0;
        for (int k = q; k < n; ++k)
          for (int i = 0; i < n; ++i) z[i] += d[k] * J[k][i];
        double rmax = 0.0;
        for (int j = q - 1; j >= 0; --j) {
          double s = d[j];
          for (int k = j + 1; k < q; ++k) s -= R[k][j] * r[k];
          r[j] = s / R[j][j];
          rmax = std::max(rmax, std::fabs(r[j]));
        }
        double t1 = INF;
        int l = -1;
        for (int j = 0; j < q; ++j) {
          if (r[j] > 1e-13 * rmax && r[j] > 0.0) {
            const double t = u[j] / r[j];
            if (t < t1) { t1 = t; l = j; }
          }
        }
        const bool dependent = zn <= 1e-26 * dn;
        const double t2 = dependent ? INF : std::max(0.0, -sp / zn);
        const double t = std::min(t1, t2);
        if (t == INF) return INFEASIBLE;
        if (t2 == INF) {
          for (int j = 0; j < q; ++j) u[j] -= t * r[j];
          up += t;
          drop(l);
          continue;
        }
        for (int i = 0; i < n; ++i) x[i] += t * z[i];
        for (int j = 0; j < q; ++j) u[j] -= t * r[j];
        up += t;
        if (t2 <= t1) {
          add(p, up);
          break;
        }
        drop(l);
        sp = c.value(p, x) - c.b[p];
      }
    }
  }

  // w^T J2 J2^T w over the free columns of J.
  double free_quad(const double* w) const {
    double s = 0.0;
    for (int k = q; k < n; ++k) {
      const double t = dot(J[k], w, n);
      s += t * t;
    }
    return s;
  }
};

}  // namespace

extern "C" {

struct MFConfig {
  const int* kp_body;      // NKP, in the order of the keypoint mapping
  const int* corner_body;  // 8: left sole spheres 1 to 4, then right
  const int* stick_body;   // 8: holosoma's foot-sticking links
  const int* stick_side;   // 8: 0 left, 1 right
  int npair;
  const int* pairs;        // npair x 2 self-collision geoms
  const double* qa_lb;     // NA
  const double* qa_ub;     // NA
  const double* qa_vmax;   // NA: speed limit per second, INFINITY where none
  const int* rot_body;     // 6: left_hand, right_hand, head, chest, left_foot, right_foot
  const unsigned char* geom_coll;    // ngeom: contype or conaffinity nonzero
  const unsigned char* geom_ground;  // ngeom
  const unsigned char* geom_obj;     // ngeom
  double w_lap, w_smooth, w_height;
  double step_size, pen_tol, stick_tol, sc_tol, threshold, corner_radius;
  int n_iter_first, n_iter;
};

}  // extern "C"

namespace {

struct MeshRow {  // residual_i = sum_e coef_e * p_{idx_e} + c
  int e0, e1;
  double c[3];
};

struct Solver {
  MFConfig cfg;
  mjModel* m = nullptr;
  mjData* d = nullptr;
  int nq = 0, nv = 0;
  int qa_dof[NA];  // -1 for the quaternion columns 3 to 6
  std::vector<int> pairs;
  std::vector<int> kp_body, corner_body, stick_body, stick_side, rot_body;
  std::vector<double> qa_lb, qa_ub, qa_vmax;
  std::vector<unsigned char> coll, ground, obj;
  std::vector<int> robot_body;

  int T = 0, nfixed = 0;
  std::vector<double> q_locked, human, lift, rot_target;
  std::vector<unsigned char> stick, swing;
  std::vector<double> static_pts;
  double w_rot = 0.0, dt = 0.0;
  double lb[NA], ub[NA];

  std::vector<MeshRow> rows;
  std::vector<int> ent_idx;
  std::vector<double> ent_coef;
  double M[NKP][NKP], hvec[NKP][3];
  std::vector<int> inc_off, inc_tet, nbr;
  std::vector<long long> stamp;  // 64-bit: a cached solver runs many segments
  long long stamp_id = 0;

  double q[QMAX], qprev[QMAX];
  double p[NKP][3], Jk[NKP][3][NA];
  double corner_last[8][3];
  double jacp[3 * QMAX], jacr[3 * QMAX];
  double E2[3][4];
  int n = NA, nswing = 0;
  double G[NMAX * NMAX], g[NMAX];
  double dsmooth[NA];
  int nrot = 0;
  double Rrot[18][NA], erot[18];
  int swing_foot[2];
  double hz_row[2][NA], hz_rhs[2];
  enum class RowKind { Collision, SelfCollision, Sticking };
  struct ContactRow { double a[NA]; double b; RowKind kind; };
  std::vector<ContactRow> crow;
  Rows cons;
  GI gi;

  bool init(const MFConfig* c, const mjModel* model) {
    cfg = *c;
    m = mj_copyModel(nullptr, model);
    if (!m) return false;
    d = mj_makeData(m);
    nq = m->nq;
    nv = m->nv;
    if (nq > QMAX || nv > QMAX) return false;
    for (int k = 0; k < NA; ++k) qa_dof[k] = -1;
    for (int k = 0; k < 3; ++k) qa_dof[k] = k;
    for (int j = 1; j < m->njnt; ++j) {
      const int t = m->jnt_type[j];
      if (t == mjJNT_HINGE || t == mjJNT_SLIDE) {
        const int qa = m->jnt_qposadr[j];
        if (qa < NA) qa_dof[qa] = m->jnt_dofadr[j];
      }
    }
    kp_body.assign(cfg.kp_body, cfg.kp_body + NKP);
    corner_body.assign(cfg.corner_body, cfg.corner_body + 8);
    stick_body.assign(cfg.stick_body, cfg.stick_body + 8);
    stick_side.assign(cfg.stick_side, cfg.stick_side + 8);
    rot_body.assign(cfg.rot_body, cfg.rot_body + 6);
    pairs.assign(cfg.pairs, cfg.pairs + 2 * cfg.npair);
    coll.assign(cfg.geom_coll, cfg.geom_coll + m->ngeom);
    ground.assign(cfg.geom_ground, cfg.geom_ground + m->ngeom);
    obj.assign(cfg.geom_obj, cfg.geom_obj + m->ngeom);
    qa_lb.assign(cfg.qa_lb, cfg.qa_lb + NA);
    qa_ub.assign(cfg.qa_ub, cfg.qa_ub + NA);
    qa_vmax.assign(cfg.qa_vmax, cfg.qa_vmax + NA);
    // The caller's arrays live only during this call.
    cfg.kp_body = cfg.corner_body = cfg.stick_body = cfg.stick_side = cfg.pairs = cfg.rot_body = nullptr;
    cfg.qa_lb = cfg.qa_ub = cfg.qa_vmax = nullptr;
    cfg.geom_coll = cfg.geom_ground = cfg.geom_obj = nullptr;
    robot_body.assign(m->nbody, 0);
    const int root = m->body_rootid[kp_body[0]];
    for (int b = 1; b < m->nbody; ++b) robot_body[b] = m->body_rootid[b] == root;
    // holosoma's prefilter: mj_collision with every margin at the threshold. Robot geoms get conaffinity 0,
    // so MuJoCo skips robot-robot pairs, which holosoma drops, and keeps robot-ground and robot-object pairs.
    for (int gidx = 0; gidx < m->ngeom; ++gidx) {
      m->geom_margin[gidx] = cfg.threshold;
      if (robot_body[m->geom_bodyid[gidx]]) m->geom_conaffinity[gidx] = 0;
    }
    return true;
  }

  void kinematics(const double* qpos) {
    std::memcpy(d->qpos, qpos, sizeof(double) * nq);
    mj_kinematics(m, d);
    mj_comPos(m, d);
  }

  void make_E2() {
    const double w = d->qpos[3], x = d->qpos[4], y = d->qpos[5], z = d->qpos[6];
    const double E[3][4] = {{-x, w, z, -y}, {-y, -z, w, x}, {-z, y, -x, w}};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 4; ++j) E2[i][j] = 2.0 * E[i][j];
  }

  // (3 x nv) Jacobian to (3 x NA) qpos coordinates, with holosoma's qdot-to-qvel map.
  void map_qa(const double* jac, double out[3][NA]) const {
    for (int i = 0; i < 3; ++i) {
      const double* r = jac + i * nv;
      out[i][0] = r[0]; out[i][1] = r[1]; out[i][2] = r[2];
      for (int j = 0; j < 4; ++j) out[i][3 + j] = r[3] * E2[0][j] + r[4] * E2[1][j] + r[5] * E2[2][j];
      for (int k = 7; k < NA; ++k) out[i][k] = r[qa_dof[k]];
    }
  }

  void point_jac(int body, const double* pt, double out[3][NA]) {
    mj_jac(m, d, jacp, nullptr, pt, body);
    map_qa(jacp, out);
  }

  // Neighbours among the fixed points from mf_fixed_edges, in place of the edges of the tetrahedra.
  std::vector<std::vector<int>> fixed_nbr;

  void prepare_mesh(int f, const int* tets, int ntet, const double* fixed) {
    const int V = NKP + nfixed;
    const double* hk = human.data() + (size_t)f * NKP * 3;
    auto hv = [&](int i) -> const double* { return i < NKP ? hk + 3 * i : fixed + 3 * (i - NKP); };
    inc_off.assign(V + 1, 0);
    for (int t = 0; t < 4 * ntet; ++t) inc_off[tets[t] + 1]++;
    for (int i = 0; i < V; ++i) inc_off[i + 1] += inc_off[i];
    inc_tet.resize(4 * ntet);
    {
      std::vector<int> pos(inc_off.begin(), inc_off.end() - 1);
      for (int t = 0; t < ntet; ++t)
        for (int k = 0; k < 4; ++k) inc_tet[pos[tets[4 * t + k]]++] = t;
    }
    if ((int)stamp.size() < V) stamp.assign(V, 0);
    auto neighbours = [&](int i, std::vector<int>& out) {
      out.clear();
      ++stamp_id;
      stamp[i] = stamp_id;
      const bool fixed_list = i >= NKP && !fixed_nbr.empty();
      for (int e = inc_off[i]; e < inc_off[i + 1]; ++e) {
        const int* tv = tets + 4 * inc_tet[e];
        for (int k = 0; k < 4; ++k) {
          const int v = tv[k];
          if (fixed_list && v >= NKP) continue;
          if (stamp[v] != stamp_id) { stamp[v] = stamp_id; out.push_back(v); }
        }
      }
      if (fixed_list)
        for (int v : fixed_nbr[i - NKP])
          if (stamp[v] != stamp_id) { stamp[v] = stamp_id; out.push_back(v); }
    };
    // Only the rows that touch a robot vertex depend on q.
    std::vector<int> rowset;
    std::vector<char> in(V, 0);
    std::vector<int> nb;
    for (int i = 0; i < NKP; ++i) {
      if (!in[i]) { in[i] = 1; rowset.push_back(i); }
      neighbours(i, nb);
      for (int v : nb)
        if (!in[v]) { in[v] = 1; rowset.push_back(v); }
    }
    std::sort(rowset.begin(), rowset.end());
    rows.clear();
    ent_idx.clear();
    ent_coef.clear();
    std::memset(M, 0, sizeof(M));
    std::memset(hvec, 0, sizeof(hvec));
    double coef[NKP];
    for (int i : rowset) {
      neighbours(i, nb);
      const int deg = (int)nb.size();
      if (deg == 0) continue;  // holosoma: zero row, zero target
      const double w = 1.0 / deg;
      const double* vi = hv(i);
      double mean[3] = {0, 0, 0};
      for (int v : nb)
        for (int k = 0; k < 3; ++k) mean[k] += hv(v)[k];
      MeshRow r;
      for (int k = 0; k < 3; ++k) {
        const double delta = vi[k] - mean[k] / deg;
        r.c[k] = -delta;
      }
      std::fill(coef, coef + NKP, 0.0);
      if (i < NKP) coef[i] += 1.0;
      else for (int k = 0; k < 3; ++k) r.c[k] += vi[k];
      for (int v : nb) {
        if (v < NKP) coef[v] -= w;
        else for (int k = 0; k < 3; ++k) r.c[k] -= w * hv(v)[k];
      }
      r.e0 = (int)ent_idx.size();
      for (int a = 0; a < NKP; ++a)
        if (coef[a] != 0.0) { ent_idx.push_back(a); ent_coef.push_back(coef[a]); }
      r.e1 = (int)ent_idx.size();
      if (r.e1 == r.e0) continue;  // constant row
      for (int e = r.e0; e < r.e1; ++e) {
        const int a = ent_idx[e];
        for (int e2 = r.e0; e2 < r.e1; ++e2) M[a][ent_idx[e2]] += ent_coef[e] * ent_coef[e2];
        for (int k = 0; k < 3; ++k) hvec[a][k] += ent_coef[e] * r.c[k];
      }
      rows.push_back(r);
    }
  }

  void linearize(int f, const double* qa_last, const double* q_t_last) {
    std::memcpy(q, q_locked.data() + (size_t)f * nq, sizeof(double) * nq);
    std::memcpy(q, qa_last, sizeof(double) * NA);
    kinematics(q);
    make_E2();
    for (int k = 0; k < NKP; ++k) {
      const int b = kp_body[k];
      std::memcpy(p[k], d->xpos + 3 * b, sizeof(double) * 3);
      point_jac(b, p[k], Jk[k]);
    }
    const unsigned char* st = stick.data() + 2 * f;
    const unsigned char* sw = swing.data() + 2 * f;
    crow.clear();
    // Foot sticking: holosoma's two-sided window on x and y.
    for (int c = 0; c < 8; ++c) {
      if (!st[stick_side[c]]) continue;
      const int b = stick_body[c];
      double Jc[3][NA];
      point_jac(b, d->xpos + 3 * b, Jc);
      int ci = 0;
      for (int k = 0; k < 8; ++k)
        if (corner_body[k] == b) ci = k;
      for (int ax = 0; ax < 2; ++ax) {
        const double lo = corner_last[ci][ax] - d->xpos[3 * b + ax] - cfg.stick_tol;
        const double hi = lo + 2 * cfg.stick_tol;
        ContactRow r1, r2;
        for (int j = 0; j < NA; ++j) { r1.a[j] = Jc[ax][j]; r2.a[j] = -Jc[ax][j]; }
        r1.b = lo; r1.kind = RowKind::Sticking;
        r2.b = -hi; r2.kind = RowKind::Sticking;
        crow.push_back(r1);
        crow.push_back(r2);
      }
    }
    // Ground and object collision
    mj_collision(m, d);
    std::vector<std::pair<int, int>> cand;
    for (int k = 0; k < d->ncon; ++k) {
      int g1 = d->contact[k].geom[0], g2 = d->contact[k].geom[1];
      if (g1 < 0 || g2 < 0) continue;
      if (g1 > g2) std::swap(g1, g2);
      cand.emplace_back(g1, g2);
    }
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    double fromto[6];
    for (auto [g1, g2] : cand) {
      if (!coll[g1] || !coll[g2]) continue;
      if ((obj[g1] && ground[g2]) || (ground[g1] && obj[g2])) continue;
      if (!(obj[g1] || obj[g2] || ground[g1] || ground[g2])) continue;
      std::memset(fromto, 0, sizeof(fromto));
      const double dist = mj_geomDistance(m, d, g1, g2, cfg.threshold, fromto);
      if (dist <= cfg.threshold) {
        ContactRow r;
        relative_row(g1, g2, fromto, dist, r.a);
        r.b = -dist - cfg.pen_tol;
        r.kind = RowKind::Collision;
        crow.push_back(r);
      }
    }
    // Self-collision. The bounding-sphere test skips only pairs that give no row.
    const int npair = (int)pairs.size() / 2;
    for (int k = 0; k < npair; ++k) {
      const int a = pairs[2 * k], b = pairs[2 * k + 1];
      const double* pa = d->geom_xpos + 3 * a;
      const double* pb = d->geom_xpos + 3 * b;
      const double dx = pa[0] - pb[0], dy = pa[1] - pb[1], dz = pa[2] - pb[2];
      const double reach = m->geom_rbound[a] + m->geom_rbound[b] + cfg.threshold;
      if (dx * dx + dy * dy + dz * dz >= reach * reach) continue;
      std::memset(fromto, 0, sizeof(fromto));
      const double dist = mj_geomDistance(m, d, a, b, cfg.threshold, fromto);
      if (dist < cfg.threshold) {
        ContactRow r;
        relative_row(a, b, fromto, dist, r.a);
        r.b = cfg.sc_tol - dist;
        r.kind = RowKind::SelfCollision;
        crow.push_back(r);
      }
    }
    // Rotation goals: hands, head and chest, and the feet while they swing
    nrot = 0;
    nswing = 0;
    if (w_rot > 0) {
      int bodies[6], nb = 0;
      for (int k = 0; k < 4; ++k) bodies[nb++] = k;
      for (int s = 0; s < 2; ++s)
        if (sw[s]) bodies[nb++] = 4 + s;
      for (int t = 0; t < nb; ++t) {
        const int slot = bodies[t], b = rot_body[slot];
        mj_jacBody(m, d, jacp, jacr, b);
        double Jr[3][NA];
        map_qa(jacr, Jr);
        for (int i = 0; i < 3; ++i) std::memcpy(Rrot[3 * nrot + i], Jr[i], sizeof(double) * NA);
        const double* tgt = rot_target.data() + ((size_t)f * 6 + slot) * 9;
        const double* xm = d->xmat + 9 * b;
        double Rm[9];
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            Rm[3 * i + j] = tgt[3 * i] * xm[3 * j] + tgt[3 * i + 1] * xm[3 * j + 1] + tgt[3 * i + 2] * xm[3 * j + 2];
        rotvec(Rm, erot + 3 * nrot);
        ++nrot;
      }
    }
    // Swing-foot height
    for (int s = 0; s < 2; ++s) {
      if (!sw[s]) continue;
      int k = 4 * s;
      for (int c = 4 * s + 1; c < 4 * s + 4; ++c)
        if (d->xpos[3 * corner_body[c] + 2] < d->xpos[3 * corner_body[k] + 2]) k = c;
      const int b = corner_body[k];
      double Jc[3][NA];
      point_jac(b, d->xpos + 3 * b, Jc);
      std::memcpy(hz_row[nswing], Jc[2], sizeof(double) * NA);
      hz_rhs[nswing] = lift[2 * f + s] - (d->xpos[3 * b + 2] - cfg.corner_radius);
      ++nswing;
    }
    for (int j = 0; j < NA; ++j) dsmooth[j] = q_t_last[j] - qa_last[j];
    build_cost();
  }

  // holosoma's _compute_jacobian_for_contact_relative (rows restricted to qa).
  void relative_row(int g1, int g2, const double* fromto, double dist, double* out) {
    const double v[3] = {fromto[0] - fromto[3], fromto[1] - fromto[4], fromto[2] - fromto[5]};
    const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    double nh[3] = {0, 0, 0};
    if (len > 1e-12) {
      const double s = dist > 0 ? 1.0 : (dist < 0 ? -1.0 : 0.0);
      for (int k = 0; k < 3; ++k) nh[k] = s * v[k] / len;
    } else if (ground[g2]) {
      nh[2] = dist >= 0 ? 1.0 : -1.0;
    } else if (ground[g1]) {
      nh[2] = dist >= 0 ? -1.0 : 1.0;
    }
    for (int j = 0; j < NA; ++j) out[j] = 0.0;
    const int b1 = m->geom_bodyid[g1], b2 = m->geom_bodyid[g2];
    double Jc[3][NA];
    if (robot_body[b1]) {
      point_jac(b1, fromto, Jc);
      for (int j = 0; j < NA; ++j) out[j] += nh[0] * Jc[0][j] + nh[1] * Jc[1][j] + nh[2] * Jc[2][j];
    }
    if (robot_body[b2]) {
      point_jac(b2, fromto + 3, Jc);
      for (int j = 0; j < NA; ++j) out[j] -= nh[0] * Jc[0][j] + nh[1] * Jc[1][j] + nh[2] * Jc[2][j];
    }
  }

  // scipy Rotation.from_matrix(R).as_rotvec() for a proper rotation matrix (row-major).
  static void rotvec(const double* R, double* out) {
    const double tr = R[0] + R[4] + R[8];
    double dg[4] = {R[0], R[4], R[8], tr};
    int k = 0;
    for (int i = 1; i < 4; ++i)
      if (dg[i] > dg[k]) k = i;
    double qx, qy, qz, qw;
    if (k == 3) {
      qx = R[7] - R[5]; qy = R[2] - R[6]; qz = R[3] - R[1]; qw = 1 + tr;
    } else {
      const int i = k, j = (i + 1) % 3, l = (j + 1) % 3;
      double qv[3];
      qv[i] = 1 - tr + 2 * R[4 * i];
      qv[j] = R[3 * j + i] + R[3 * i + j];
      qv[l] = R[3 * l + i] + R[3 * i + l];
      qw = R[3 * l + j] - R[3 * j + l];
      qx = qv[0]; qy = qv[1]; qz = qv[2];
    }
    double nrm = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    qx /= nrm; qy /= nrm; qz /= nrm; qw /= nrm;
    if (qw < 0) { qx = -qx; qy = -qy; qz = -qz; qw = -qw; }
    const double s = std::sqrt(qx * qx + qy * qy + qz * qz);
    const double angle = 2 * std::atan2(s, qw);
    double scale;
    if (angle <= 1e-3) {
      const double a2 = angle * angle;
      scale = 2 + a2 / 12 + 7 * a2 * a2 / 2880;
    } else {
      scale = angle / std::sin(angle / 2);
    }
    out[0] = scale * qx; out[1] = scale * qy; out[2] = scale * qz;
  }

  // 1/2 x^T G x + g^T x over x = (dqa, one slack per swinging foot)
  void build_cost() {
    n = NA + nswing;
    std::fill(G, G + n * n, 0.0);
    std::fill(g, g + n, 0.0);
    const double wl = 2.0 * cfg.w_lap;
    // Laplacian: 2 w J_V^T (M x I3) J_V and 2 w J_V^T (M p + h)
    static thread_local double W[NKP][3][NA];
    for (int a = 0; a < NKP; ++a) {
      double y[3] = {hvec[a][0], hvec[a][1], hvec[a][2]};
      for (int i = 0; i < 3; ++i) std::fill(W[a][i], W[a][i] + NA, 0.0);
      for (int b = 0; b < NKP; ++b) {
        const double mab = M[a][b];
        if (mab == 0.0) continue;
        for (int i = 0; i < 3; ++i) {
          y[i] += mab * p[b][i];
          const double* jb = Jk[b][i];
          double* wa = W[a][i];
          for (int j = 0; j < NA; ++j) wa[j] += mab * jb[j];
        }
      }
      for (int i = 0; i < 3; ++i) {
        const double* ja = Jk[a][i];
        for (int j = 0; j < NA; ++j) g[j] += wl * ja[j] * y[i];
      }
    }
    for (int a = 0; a < NKP; ++a)
      for (int i = 0; i < 3; ++i) {
        const double* ja = Jk[a][i];
        const double* wa = W[a][i];
        for (int r = 0; r < NA; ++r) {
          const double s = wl * ja[r];
          if (s == 0.0) continue;
          double* Gr = G + r * n;
          for (int cidx = 0; cidx < NA; ++cidx) Gr[cidx] += s * wa[cidx];
        }
      }
    const double ws = 2.0 * cfg.w_smooth;
    for (int j = 0; j < NA; ++j) {
      G[j * n + j] += ws;
      g[j] -= ws * dsmooth[j];
    }
    if (nrot) {
      const double wr = 2.0 * w_rot;
      for (int k = 0; k < 3 * nrot; ++k) {
        const double* rk = Rrot[k];
        for (int r = 0; r < NA; ++r) {
          const double s = wr * rk[r];
          if (s == 0.0) continue;
          double* Gr = G + r * n;
          for (int cidx = 0; cidx < NA; ++cidx) Gr[cidx] += s * rk[cidx];
          g[r] -= s * erot[k];
        }
      }
    }
    for (int s = 0; s < nswing; ++s) G[(NA + s) * n + NA + s] += 2.0 * cfg.w_height;
    for (int r = 0; r < n; ++r)
      for (int cidx = r + 1; cidx < n; ++cidx) {
        const double v = 0.5 * (G[r * n + cidx] + G[cidx * n + r]);
        G[r * n + cidx] = G[cidx * n + r] = v;
      }
  }

  void build_rows(int level, const double* qa_last) {
    cons.clear(n);
    for (const auto& r : crow) {
      if (r.kind == RowKind::SelfCollision && level >= 1) continue;
      if (r.kind == RowKind::Collision && level >= 2) continue;
      double* a = cons.dense(r.b);
      std::memcpy(a, r.a, sizeof(double) * NA);
    }
    for (int s = 0; s < nswing; ++s) {  // a^T dqa + slack >= z* - z_sole; slack >= 0
      double* a = cons.dense(hz_rhs[s]);
      std::memcpy(a, hz_row[s], sizeof(double) * NA);
      a[NA + s] = 1.0;
      cons.bound(NA + s, 1.0, 0.0);
    }
    for (int j = 0; j < NA; ++j) {
      cons.bound(j, 1.0, lb[j] - qa_last[j]);
      cons.bound(j, -1.0, -(ub[j] - qa_last[j]));
    }
  }

  Status solve_qp(bool first_frame, double* x) {
    double Gm[NMAX * NMAX];
    std::memcpy(Gm, G, sizeof(double) * n * n);
    if (!gi.factor(Gm, n)) return FAILED;
    const Status st = gi.solve(g, cons);
    if (st != OK) return st;
    std::memcpy(x, gi.x, sizeof(double) * n);
    const double r = cfg.step_size;
    double nrm = std::sqrt(dot(x, x, NA));
    if (nrm <= r) return OK;
    // Trust region active: find mu >= 0 with |x(mu)| = r, x(mu) the solution with G + 2 mu I on dqa.
    double xs[NMAX];
    std::memcpy(xs, x, sizeof(double) * n);
    double lo = 0.0, hi = INF, mu = 0.0;
    double w[NMAX];
    auto psi_at = [&](double mu_, double& psi, double& dpsi) -> Status {
      std::memcpy(Gm, G, sizeof(double) * n * n);
      for (int j = 0; j < NA; ++j) Gm[j * n + j] += 2.0 * mu_;
      if (!gi.factor(Gm, n)) return FAILED;
      const Status s = gi.solve(g, cons);
      if (s != OK) return s;
      const double nr = std::sqrt(dot(gi.x, gi.x, NA));
      psi = 1.0 / nr - 1.0 / r;
      for (int j = 0; j < n; ++j) w[j] = j < NA ? gi.x[j] : 0.0;
      dpsi = 2.0 * gi.free_quad(w) / (nr * nr * nr);
      return OK;
    };
    double psi = 1.0 / nrm - 1.0 / r, dpsi;
    {
      for (int j = 0; j < n; ++j) w[j] = j < NA ? x[j] : 0.0;
      dpsi = 2.0 * gi.free_quad(w) / (nrm * nrm * nrm);
    }
    for (int it = 0; it < 200; ++it) {
      // Newton on psi(mu) = 1/|x(mu)| - 1/r, which increases with mu, kept inside the bracket. Without an
      // upper bracket, mu grows at most tenfold per step, because the active set can change on the way.
      double next = dpsi > 0 ? mu - psi / dpsi : INF;
      if (hi == INF) {
        next = std::min(next, std::max(10.0 * mu, 1e-2));
        if (!(next > lo)) next = std::max(10.0 * mu, 1e-2);
      } else if (!(next > lo && next < hi)) {
        next = lo > 0 && hi > 100 * lo ? std::sqrt(lo * hi) : 0.5 * (lo + hi);
      }
      if (next > 1e12) {  // The ball misses the polyhedron. holosoma then drops the ball on the first frame.
        if (first_frame) { std::memcpy(x, xs, sizeof(double) * n); return OK; }
        return INFEASIBLE;
      }
      mu = next;
      const Status s = psi_at(mu, psi, dpsi);
      if (s != OK) return s;
      const double nr = std::sqrt(dot(gi.x, gi.x, NA));
      if (std::fabs(nr - r) <= 1e-11 * r || (hi < INF && hi - lo <= 1e-15 * hi)) {
        std::memcpy(x, gi.x, sizeof(double) * n);
        return OK;
      }
      if (psi < 0) lo = mu; else hi = mu;
    }
    return FAILED;
  }

  double cost_at(const double* x) const {
    double P[NKP][3];
    for (int a = 0; a < NKP; ++a)
      for (int i = 0; i < 3; ++i) P[a][i] = p[a][i] + dot(Jk[a][i], x, NA);
    double c = 0.0;
    for (const auto& r : rows) {
      double v[3] = {r.c[0], r.c[1], r.c[2]};
      for (int e = r.e0; e < r.e1; ++e)
        for (int i = 0; i < 3; ++i) v[i] += ent_coef[e] * P[ent_idx[e]][i];
      c += v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    }
    c *= cfg.w_lap;
    double s = 0.0;
    for (int j = 0; j < NA; ++j) s += (x[j] - dsmooth[j]) * (x[j] - dsmooth[j]);
    c += cfg.w_smooth * s;
    if (nrot) {
      double rr = 0.0;
      for (int k = 0; k < 3 * nrot; ++k) {
        const double v = dot(Rrot[k], x, NA) - erot[k];
        rr += v * v;
      }
      c += w_rot * rr;
    }
    for (int s2 = 0; s2 < nswing; ++s2) c += cfg.w_height * x[NA + s2] * x[NA + s2];
    return c;
  }

  static bool isclose(double a, double b) {
    if (std::isinf(a) || std::isinf(b)) return a == b;
    return std::fabs(a - b) <= 1e-8 + 1e-5 * std::fabs(b);
  }

  dt::Triangulation tri;
  dt::Triangulation::Snapshot ground_snap;
  bool ground_ready = false;
  std::vector<double> tri_static, tri_pts;
  std::vector<int> tri_idx, tri_tets;

  bool triangulate(int f, const double* fixed) {
    const int n = NKP + nfixed;
    tri_pts.resize(3 * (size_t)n);
    std::memcpy(tri_pts.data(), &human[(size_t)f * NKP * 3], sizeof(double) * NKP * 3);
    if (!tri_static.empty()) {
      if (!ground_ready) {
        std::memcpy(tri_pts.data() + 3 * NKP, tri_static.data(), sizeof(double) * 3 * nfixed);
        tri_idx.resize(nfixed);
        for (int i = 0; i < nfixed; ++i) tri_idx[i] = NKP + i;
        if (!tri.build(tri_pts.data(), tri_idx.data(), nfixed)) return false;
        tri.save(ground_snap);
        ground_ready = true;
      }
      tri.restore(ground_snap, tri_pts.data());
      for (int i = 0; i < NKP; ++i)
        if (!tri.insert(i)) return false;
    } else {
      std::memcpy(tri_pts.data() + 3 * NKP, fixed, sizeof(double) * 3 * nfixed);
      tri_idx.resize(n);
      for (int i = 0; i < n; ++i) tri_idx[i] = i;
      if (!tri.build(tri_pts.data(), tri_idx.data(), n)) return false;
    }
    tri.finite_tets(tri_tets);
    return true;
  }

  void run_frame(int f, const int* tets, int ntet, const double* fixed, double* out_q) {
    prepare_mesh(f, tets, ntet, fixed);
    // The first frame leaves the rest pose in no time, so only the joint limits bound it.
    for (int j = 0; j < NA; ++j) {
      lb[j] = f == 0 ? qa_lb[j] : std::max(qa_lb[j], qprev[j] - qa_vmax[j] * dt);
      ub[j] = f == 0 ? qa_ub[j] : std::min(qa_ub[j], qprev[j] + qa_vmax[j] * dt);
    }
    kinematics(qprev);
    for (int k = 0; k < 8; ++k) std::memcpy(corner_last[k], d->xpos + 3 * corner_body[k], sizeof(double) * 3);
    double qn[QMAX];
    std::memcpy(qn, qprev, sizeof(double) * nq);
    double last_cost = INF;
    const int nit = f == 0 ? cfg.n_iter_first : cfg.n_iter;
    double x[NMAX];
    for (int it = 0; it < nit; ++it) {
      linearize(f, qn, qprev);
      // holosoma's relaxation: drop the self-collision rows, then also the collision rows.
      bool solved = false;
      for (int level = 0; level < 3 && !solved; ++level) {
        build_rows(level, qn);
        solved = solve_qp(f == 0, x) == OK;
      }
      if (!solved) break;
      const double cost = cost_at(x);
      double qs[QMAX];
      std::memcpy(qs, q, sizeof(double) * nq);
      for (int j = 0; j < NA; ++j) qs[j] += x[j];
      const double nrm = std::sqrt(qs[3] * qs[3] + qs[4] * qs[4] + qs[5] * qs[5] + qs[6] * qs[6]) + 1e-12;
      for (int j = 3; j < 7; ++j) qs[j] /= nrm;
      std::memcpy(qn, qs, sizeof(double) * nq);
      if (isclose(cost, last_cost)) break;
      last_cost = cost;
    }
    std::memcpy(out_q, qn, sizeof(double) * nq);
    std::memcpy(qprev, qn, sizeof(double) * nq);
  }
};

}  // namespace

extern "C" {

void* mf_new_model(const MFConfig* cfg, const mjModel* model) {
  auto* s = new Solver();
  if (!s->init(cfg, model)) {
    delete s;
    return nullptr;
  }
  return s;
}

void mf_free(void* h) {
  auto* s = (Solver*)h;
  if (s->d) mj_deleteData(s->d);
  if (s->m) mj_deleteModel(s->m);
  delete s;
}

// Copies the segment: q_locked (T x nq), human keypoints (T x NKP x 3), stick and swing (T x 2), lift
// (T x 2), rotation targets (T x 6 x 9), the ground points (nfixed x 3) or null for objects, and the frame
// period dt in seconds.
void mf_begin(void* h, int T, int nfixed, const double* q_locked, const double* human, const unsigned char* stick,
             const unsigned char* swing, const double* lift, const double* rot_target, const double* static_pts,
             double w_rot, double dt) {
  auto* s = (Solver*)h;
  s->T = T;
  s->nfixed = nfixed;
  s->q_locked.assign(q_locked, q_locked + (size_t)T * s->nq);
  s->human.assign(human, human + (size_t)T * NKP * 3);
  s->stick.assign(stick, stick + 2 * T);
  s->swing.assign(swing, swing + 2 * T);
  s->lift.assign(lift, lift + 2 * T);
  s->rot_target.assign(rot_target, rot_target + (size_t)T * 54);
  if (static_pts) s->static_pts.assign(static_pts, static_pts + 3 * nfixed);
  else s->static_pts.clear();
  s->w_rot = w_rot;
  s->dt = dt;
  s->tri_static.clear();
  s->ground_ready = false;
  s->fixed_nbr.clear();
  std::memcpy(s->qprev, q_locked, sizeof(double) * s->nq);
}

// Ground points (nfixed x 3) for the delaunay.h tetrahedra of mf_run. They can differ from the ground
// points of the cost. Without this call, mf_run triangulates the fixed points of each frame.
void mf_triangulation(void* h, const double* tri_static) {
  auto* s = (Solver*)h;
  s->tri_static.assign(tri_static, tri_static + 3 * (size_t)s->nfixed);
}

// Solves frames f0 to f1 - 1. tet_off (f1 - f0 + 1) indexes tets, 4 ints per tetrahedron. pts holds the
// fixed points of each frame (objects), or is null for the ground points of mf_begin. With tets null,
// the frames use delaunay.h. Returns -1, or the first frame whose tetrahedralization failed.
int mf_run(void* h, int f0, int f1, const int* tet_off, const int* tets, const double* pts, double* out_q) {
  auto* s = (Solver*)h;
  for (int f = f0; f < f1; ++f) {
    const int k = f - f0;
    const double* fixed = pts ? pts + (size_t)k * s->nfixed * 3 : s->static_pts.data();
    if (tets) {
      s->run_frame(f, tets + 4 * tet_off[k], tet_off[k + 1] - tet_off[k], fixed, out_q + (size_t)f * s->nq);
      continue;
    }
    if (!s->triangulate(f, fixed)) return f;
    s->run_frame(f, s->tri_tets.data(), (int)s->tri_tets.size() / 4, fixed, out_q + (size_t)f * s->nq);
  }
  return -1;
}

// Edges among the fixed points of mf_begin (index pairs) that replace their edges in the tetrahedra until
// the next mf_begin. The exact ground grid has co-spherical ties, which qhull breaks at random.
void mf_fixed_edges(void* h, int nedge, const int* edges) {
  auto* s = (Solver*)h;
  s->fixed_nbr.assign(s->nfixed, {});
  for (int e = 0; e < nedge; ++e) {
    const int a = edges[2 * e], b = edges[2 * e + 1];
    s->fixed_nbr[a].push_back(NKP + b);
    s->fixed_nbr[b].push_back(NKP + a);
  }
}

}  // extern "C"
