// PlaitMSA - consistency-based protein multiple sequence aligner.
// Written from scratch for this benchmark; see NOTES.md for the algorithm.
//
// Pipeline:
//   1. all-pairs posterior match probabilities from pair-HMM forward/backward
//      (scaled probability space, odds-ratio emissions), several models mixed
//   2. expected-accuracy distances -> UPGMA guide tree -> sequence weights
//   3. weighted consistency transformation of the sparse posterior matrices
//   4. progressive maximum-expected-accuracy profile alignment on the tree
//   5. iterative refinement by tree / leave-one-out / random bipartitions
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace std;

// ---------------------------------------------------------------- utilities

static double nowSec() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
static double g_t0 = 0;

static double envd(const char* name, double def) {
    const char* s = getenv(name);
    if (!s || !*s) return def;
    return atof(s);
}

template <class F>
static void parallel_for(int n, int nthreads, F f) {
    if (n <= 0) return;
    if (nthreads <= 1 || n == 1) {
        for (int i = 0; i < n; i++) f(i, 0);
        return;
    }
    atomic<int> next(0);
    auto worker = [&](int tid) {
        int i;
        while ((i = next.fetch_add(1)) < n) f(i, tid);
    };
    vector<thread> th;
    int nt = min(nthreads, n);
    for (int t = 1; t < nt; t++) th.emplace_back(worker, t);
    worker(0);
    for (auto& t : th) t.join();
}

// ---------------------------------------------------------------- alphabet

static const char* AA = "ARNDCQEGHILKMFPSTWYV";
static const int NA = 21;  // 20 amino acids + unknown

static const int B62[20][20] = {
    // A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    {4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0},
    {-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3},
    {-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3},
    {-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3},
    {0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1},
    {-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2},
    {-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2},
    {0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3},
    {-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3},
    {-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3},
    {-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1},
    {-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2},
    {-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1},
    {-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1},
    {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2},
    {1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2},
    {0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0},
    {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3},
    {-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1},
    {0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4}};

static int encodeChar(char c) {
    static int tab[256];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 256; i++) tab[i] = 20;
        for (int i = 0; i < 20; i++) {
            tab[(unsigned char)AA[i]] = i;
            tab[(unsigned char)tolower(AA[i])] = i;
        }
        init = true;
    }
    return tab[(unsigned char)c];
}

struct Seq {
    string header;
    string res;
    vector<uint8_t> code;
};

static bool isGapChar(char c) { return c == '-' || c == '~' || c == '.' || c == '+' || c == '#'; }

static vector<Seq> readFasta(const string& path) {
    vector<Seq> seqs;
    ifstream in(path);
    if (!in) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    string line;
    while (getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '>') {
            seqs.emplace_back();
            seqs.back().header = line.substr(1);
        } else if (!seqs.empty()) {
            for (char c : line) {
                if (isspace((unsigned char)c) || isGapChar(c)) continue;
                seqs.back().res.push_back(c);
            }
        }
    }
    for (auto& s : seqs) {
        s.code.resize(s.res.size());
        for (size_t i = 0; i < s.res.size(); i++) s.code[i] = (uint8_t)encodeChar(s.res[i]);
    }
    return seqs;
}

// ---------------------------------------------------------------- pair model

struct PairModel {
    double initM, initI[2];
    double endM, endI[2];  // termination weights
    double tMM, tMI[2], tII[2], tIM[2];
    double W[NA][NA];  // match odds ratios
    bool local = false;
    double localStart = 0, localEnd = 0;
};

// odds matrix from BLOSUM62 half-bit scores raised to a temperature
static void setOdds(PairModel& md, double beta) {
    for (int a = 0; a < NA; a++)
        for (int b = 0; b < NA; b++) {
            double s;
            if (a < 20 && b < 20)
                s = B62[a][b];
            else
                s = -0.5;
            md.W[a][b] = exp(beta * s * 0.5 * M_LN2);
        }
}

// experimental: load a substitution matrix in NCBI text format (scores in 1/unit bits)
static bool loadOdds(PairModel& md, const char* path, double unit, double beta) {
    ifstream in(path);
    if (!in) return false;
    string line, cols;
    double sc[NA][NA];
    for (int a = 0; a < NA; a++)
        for (int b = 0; b < NA; b++) sc[a][b] = -1.0;
    while (getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (cols.empty()) {
            for (char c : line)
                if (!isspace((unsigned char)c)) cols.push_back(c);
            continue;
        }
        size_t p = 0;
        while (p < line.size() && isspace((unsigned char)line[p])) p++;
        if (p >= line.size()) continue;
        char rc = line[p++];
        const char* q = strchr(AA, rc);
        if (!q) continue;
        int a = (int)(q - AA);
        const char* ptr = line.c_str() + p;
        for (size_t k = 0; k < cols.size(); k++) {
            char* end;
            double v = strtod(ptr, &end);
            if (end == ptr) break;
            ptr = end;
            const char* qq = strchr(AA, cols[k]);
            if (qq) sc[a][(int)(qq - AA)] = v;
        }
    }
    for (int a = 0; a < NA; a++)
        for (int b = 0; b < NA; b++) {
            double v = (a < 20 && b < 20) ? sc[a][b] : -0.5 * unit / 2.0;
            md.W[a][b] = exp(beta * v * M_LN2 / unit);
        }
    return true;
}

static PairModel makeModel(double beta, double o1, double e1, double o2, double e2, double iM, double i1,
                           double i2) {
    PairModel md;
    setOdds(md, beta);
    md.initM = iM;
    md.initI[0] = i1;
    md.initI[1] = i2;
    md.tMI[0] = o1;
    md.tMI[1] = o2;
    md.tII[0] = e1;
    md.tII[1] = e2;
    md.tMM = 1.0 - 2 * o1 - 2 * o2;
    md.tIM[0] = 1.0 - e1;
    md.tIM[1] = 1.0 - e2;
    md.endM = iM;
    md.endI[0] = i1;
    md.endI[1] = i2;
    if (envd("PLAIT_ENDSYM", 1) > 0) {
        // make a trailing gap cost the same as a leading one: start->I * (I->M) == (M->I) * I->end
        if (o1 > 0) md.endI[0] = i1 * md.tIM[0] / o1;
        if (o2 > 0) md.endI[1] = i2 * md.tIM[1] / o2;
    }
    return md;
}

struct Workspace {
    vector<double> fM, prof, sf, ebuf, qx, pyt, px, py;
    vector<double> r[20];
    vector<float> P, P2, dp0, dp1;
};

struct SeqGen {
    const double* prof;
    const uint8_t* x;
    int W1;
    inline const double* row(int i, double*) const { return prof + (size_t)x[i] * W1; }
};
// profile-profile emission odds: sum_b QX[i][b] * PY[j][b]
struct ProfGen {
    const double* QX;   // n x NA
    const double* PYt;  // NA x W1
    int W1, m;
    inline const double* row(int i, double* buf) const {
        const double* q = QX + (size_t)i * NA;
        for (int j = 0; j < W1; j++) buf[j] = 0;
        for (int b = 0; b < NA; b++) {
            const double qb = q[b];
            const double* pp = PYt + (size_t)b * W1;
            for (int j = 1; j <= m; j++) buf[j] += qb * pp[j];
        }
        return buf;
    }
};

// Posterior probability that x_i is aligned to y_j, written to P[(i)*m + j]
// (0-based).  Scaled forward/backward in probability space.  gen.row(i) gives
// the match odds of x_i against y_1..y_m (1-based in the returned row).
template <class G>
static void pairPosteriorG(const PairModel& md, const G& gen, int n, int m, Workspace& ws, float* P) {
    if (n == 0 || m == 0) return;
    const int W1 = m + 2;
    const int SC = 16;  // rows between rescalings
    ws.ebuf.resize(W1 + 1);
    ws.fM.resize((size_t)(n + 1) * W1);
    ws.sf.resize(n + 2);
    for (int k = 0; k < 14; k++) ws.r[k].assign(W1 + 1, 0.0);
    double* __restrict X1p = ws.r[0].data();
    double* __restrict X2p = ws.r[1].data();
    double* __restrict X1c = ws.r[2].data();
    double* __restrict X2c = ws.r[3].data();
    double* __restrict Gp = ws.r[4].data();
    double* __restrict Gc = ws.r[5].data();
    const double tMM = md.tMM, o1 = md.tMI[0], o2 = md.tMI[1], e1 = md.tII[0], e2 = md.tII[1],
                 c1 = md.tIM[0], c2 = md.tIM[1];
    const double iM = md.initM, i1 = md.initI[0], i2 = md.initI[1];
    const bool loc = md.local;
    const double ls = md.localStart, le = md.localEnd;
    const double e1_2 = e1 * e1, e1_3 = e1_2 * e1, e1_4 = e1_2 * e1_2;
    const double e2_2 = e2 * e2, e2_3 = e2_2 * e2, e2_4 = e2_2 * e2_2;

    // ---- forward.  G[j] = tMM*M[j] + c1*(X1[j]+Y1[j]) + c2*(X2[j]+Y2[j]) of a row,
    // so that M[i][j] = odds(i,j) * G[i-1][j-1].  Y rows are never stored.
    {
        double* M0 = &ws.fM[0];
        for (int j = 0; j < W1; j++) M0[j] = 0;
        M0[0] = iM / tMM;  // pseudo start value: M[1][1] = iM * odds
        Gp[0] = iM;
        double y1 = i1, y2 = i2;
        for (int j = 1; j <= m; j++) {
            Gp[j] = c1 * y1 + c2 * y2;
            y1 *= e1;
            y2 *= e2;
        }
    }
    ws.sf[0] = 0;
    double cum = 1.0;  // product of applied scale factors
    double yEnd1 = 0, yEnd2 = 0;
    for (int i = 1; i <= n; i++) {
        const double* __restrict pr = gen.row(i - 1, ws.ebuf.data());
        const double* __restrict Mp = &ws.fM[(size_t)(i - 1) * W1];
        double* __restrict Mc = &ws.fM[(size_t)i * W1];
        Mc[0] = 0;
        Mc[m + 1] = 0;
        if (i == 1) {
            X1c[0] = i1;
            X2c[0] = i2;
        } else {
            X1c[0] = e1 * X1p[0];
            X2c[0] = e2 * X2p[0];
        }
        const double lsw = loc ? ls * cum : 0.0;
        for (int j = 1; j <= m; j++) {
            Mc[j] = pr[j] * (Gp[j - 1] + lsw);
            X1c[j] = o1 * Mp[j] + e1 * X1p[j];
            X2c[j] = o2 * Mp[j] + e2 * X2p[j];
        }
        if (i == 1) {  // the pseudo start value must not open gaps
            // (Mp[0] is only read at j = 0, which the loop above skips)
        }
        double y1 = 0, y2 = 0;
        Gc[0] = c1 * X1c[0] + c2 * X2c[0];
        {
            // Y[j] = o*M[j-1] + e*Y[j-1], unrolled by four so the loop-carried
            // dependency is one multiply-add per four cells
            int j = 1;
            for (; j + 3 <= m; j += 4) {
                const double m0 = Mc[j - 1], m1 = Mc[j], m2 = Mc[j + 1], m3 = Mc[j + 2];
                const double a0 = o1 * m0, a1 = o1 * m1, a2 = o1 * m2, a3 = o1 * m3;
                const double p0 = a0 + e1 * y1;
                const double p1 = a1 + e1 * a0 + e1_2 * y1;
                const double p2 = a2 + e1 * a1 + e1_2 * a0 + e1_3 * y1;
                const double p3 = (a3 + e1 * a2 + e1_2 * a1 + e1_3 * a0) + e1_4 * y1;
                const double b0 = o2 * m0, b1 = o2 * m1, b2 = o2 * m2, b3 = o2 * m3;
                const double q0 = b0 + e2 * y2;
                const double q1 = b1 + e2 * b0 + e2_2 * y2;
                const double q2 = b2 + e2 * b1 + e2_2 * b0 + e2_3 * y2;
                const double q3 = (b3 + e2 * b2 + e2_2 * b1 + e2_3 * b0) + e2_4 * y2;
                Gc[j] = tMM * m1 + c1 * (X1c[j] + p0) + c2 * (X2c[j] + q0);
                Gc[j + 1] = tMM * m2 + c1 * (X1c[j + 1] + p1) + c2 * (X2c[j + 1] + q1);
                Gc[j + 2] = tMM * m3 + c1 * (X1c[j + 2] + p2) + c2 * (X2c[j + 2] + q2);
                Gc[j + 3] = tMM * Mc[j + 3] + c1 * (X1c[j + 3] + p3) + c2 * (X2c[j + 3] + q3);
                y1 = p3;
                y2 = q3;
            }
            for (; j <= m; j++) {
                const double mprev = Mc[j - 1];
                y1 = o1 * mprev + e1 * y1;
                y2 = o2 * mprev + e2 * y2;
                Gc[j] = tMM * Mc[j] + c1 * (X1c[j] + y1) + c2 * (X2c[j] + y2);
            }
        }
        ws.sf[i] = ws.sf[i - 1];
        if (i % SC == 0) {
            double mx = 0;
            for (int j = 0; j <= m; j++) mx = Gc[j] > mx ? Gc[j] : mx;
            if (mx > 0 && mx < 1e300) {
                const double inv = 1.0 / mx;
                for (int j = 0; j <= m; j++) {
                    Mc[j] *= inv;
                    X1c[j] *= inv;
                    X2c[j] *= inv;
                    Gc[j] *= inv;
                }
                y1 *= inv;
                y2 *= inv;
                ws.sf[i] += log(mx);
                cum *= inv;
                if (cum > 1e250) cum = 1e250;
            }
        }
        yEnd1 = y1;
        yEnd2 = y2;
        swap(X1p, X1c);
        swap(X2p, X2c);
        swap(Gp, Gc);
    }
    double logZ;
    if (!loc) {
        const double* Mn = &ws.fM[(size_t)n * W1];
        double z = md.endM * Mn[m] + md.endI[0] * (X1p[m] + yEnd1) + md.endI[1] * (X2p[m] + yEnd2);
        if (!(z > 0)) z = 1e-300;
        logZ = log(z) + ws.sf[n];
    } else {
        // local: Z = localEnd * sum_{i,j} M[i][j]
        double best = -1e300;
        vector<double>& rowsum = ws.r[13];
        rowsum.assign(n + 1, 0.0);
        for (int i = 1; i <= n; i++) {
            const double* f = &ws.fM[(size_t)i * W1];
            double sm = 0;
            for (int j = 1; j <= m; j++) sm += f[j];
            rowsum[i] = sm;
            if (sm > 0) best = max(best, log(sm) + ws.sf[i]);
        }
        double z = 0;
        for (int i = 1; i <= n; i++)
            if (rowsum[i] > 0) z += exp(log(rowsum[i]) + ws.sf[i] - best);
        if (!(z > 0)) z = 1e-300;
        logZ = log(z * le) + best;
    }

    // ---- backward, combined with the stored forward M
    double* __restrict bM = ws.r[6].data();
    double* __restrict bX1 = ws.r[7].data();
    double* __restrict bX2 = ws.r[8].data();
    double* __restrict nM = ws.r[9].data();
    double* __restrict nX1 = ws.r[10].data();
    double* __restrict nX2 = ws.r[11].data();
    double* __restrict E = ws.r[12].data();
    double* __restrict A = Gc;  // forward scratch is free now
    double sb = 0;
    double bcum = 1.0;
    for (int i = n; i >= 1; i--) {
        if (i == n) {
            for (int j = 0; j <= m + 1; j++) bM[j] = bX1[j] = bX2[j] = 0;
            if (!loc) {
                bM[m] = md.endM;
                bX1[m] = md.endI[0];
                bX2[m] = md.endI[1];
                double y1 = md.endI[0], y2 = md.endI[1];
                for (int j = m - 1; j >= 1; j--) {
                    bM[j] = o1 * y1 + o2 * y2;
                    y1 *= e1;
                    y2 *= e2;
                }
            } else {
                for (int j = m; j >= 1; j--) bM[j] = le;
            }
        } else {
            const double* __restrict pr = gen.row(i, ws.ebuf.data());  // residue x_{i+1}
            for (int j = 1; j <= m; j++) E[j] = pr[j] * nM[j];
            E[m + 1] = 0;
            const double lew = loc ? le * bcum : 0.0;
            for (int j = 1; j <= m; j++) {
                const double ej = E[j + 1];
                bX1[j] = c1 * ej + e1 * nX1[j];
                bX2[j] = c2 * ej + e2 * nX2[j];
                A[j] = tMM * ej + o1 * nX1[j] + o2 * nX2[j] + lew;
            }
            double y1 = 0, y2 = 0;
            int j = m;
            for (; j >= 4; j -= 4) {
                const double g0 = E[j + 1], g1 = E[j], g2 = E[j - 1], g3 = E[j - 2];
                const double a0 = c1 * g0, a1 = c1 * g1, a2 = c1 * g2, a3 = c1 * g3;
                const double p0 = a0 + e1 * y1;
                const double p1 = a1 + e1 * a0 + e1_2 * y1;
                const double p2 = a2 + e1 * a1 + e1_2 * a0 + e1_3 * y1;
                const double p3 = (a3 + e1 * a2 + e1_2 * a1 + e1_3 * a0) + e1_4 * y1;
                const double b0 = c2 * g0, b1 = c2 * g1, b2 = c2 * g2, b3 = c2 * g3;
                const double q0 = b0 + e2 * y2;
                const double q1 = b1 + e2 * b0 + e2_2 * y2;
                const double q2 = b2 + e2 * b1 + e2_2 * b0 + e2_3 * y2;
                const double q3 = (b3 + e2 * b2 + e2_2 * b1 + e2_3 * b0) + e2_4 * y2;
                bM[j] = A[j] + o1 * y1 + o2 * y2;
                bM[j - 1] = A[j - 1] + o1 * p0 + o2 * q0;
                bM[j - 2] = A[j - 2] + o1 * p1 + o2 * q1;
                bM[j - 3] = A[j - 3] + o1 * p2 + o2 * q2;
                y1 = p3;
                y2 = q3;
            }
            for (; j >= 1; j--) {
                bM[j] = A[j] + o1 * y1 + o2 * y2;
                const double ej = E[j + 1];
                y1 = c1 * ej + e1 * y1;
                y2 = c2 * ej + e2 * y2;
            }
        }
        if ((n - i) % SC == SC - 1) {
            double mx = 0;
            for (int j = 1; j <= m; j++) {
                double v = bM[j] > bX1[j] ? bM[j] : bX1[j];
                v = bX2[j] > v ? bX2[j] : v;
                mx = v > mx ? v : mx;
            }
            if (mx > 0 && mx < 1e300) {
                const double inv = 1.0 / mx;
                for (int j = 1; j <= m; j++) {
                    bM[j] *= inv;
                    bX1[j] *= inv;
                    bX2[j] *= inv;
                }
                sb += log(mx);
                bcum *= inv;
                if (bcum > 1e250) bcum = 1e250;
            }
        }
        double ex = ws.sf[i] + sb - logZ;
        if (ex > 700) ex = 700;
        if (ex < -700) ex = -700;
        const double fac = exp(ex);
        const double* __restrict f = &ws.fM[(size_t)i * W1];
        float* __restrict prow = P + (size_t)(i - 1) * m;
        for (int j = 1; j <= m; j++) {
            double v = f[j] * bM[j] * fac;
            v = v < 1.0 ? v : 1.0;
            prow[j - 1] = (float)(v > 0.0 ? v : 0.0);
        }
        swap(bM, nM);
        swap(bX1, nX1);
        swap(bX2, nX2);
    }
}

static void pairPosterior(const PairModel& md, const uint8_t* x, int n, const uint8_t* y, int m,
                          Workspace& ws, float* P) {
    if (n == 0 || m == 0) return;
    const int W1 = m + 2;
    ws.prof.resize((size_t)NA * W1);
    for (int a = 0; a < NA; a++) {
        double* p = &ws.prof[(size_t)a * W1];
        p[0] = 0;
        for (int j = 1; j <= m; j++) p[j] = md.W[a][y[j - 1]];
        p[m + 1] = 0;
    }
    SeqGen g{ws.prof.data(), x, W1};
    pairPosteriorG(md, g, n, m, ws, P);
}

// maximum expected accuracy score of a pairwise alignment on a dense posterior matrix
static float meaScore(const float* P, int n, int m, Workspace& ws) {
    ws.dp0.assign(m + 1, 0.f);
    ws.dp1.assign(m + 1, 0.f);
    float* prev = ws.dp0.data();
    float* cur = ws.dp1.data();
    for (int i = 1; i <= n; i++) {
        const float* p = P + (size_t)(i - 1) * m;
        cur[0] = 0;
        for (int j = 1; j <= m; j++) {
            float d = prev[j - 1] + p[j - 1];
            float u = prev[j];
            float l = cur[j - 1];
            float b = d > u ? d : u;
            cur[j] = b > l ? b : l;
        }
        swap(prev, cur);
    }
    return prev[m];
}

// ---------------------------------------------------------------- sparse matrices

struct SparseMat {
    int n = 0, m = 0;
    vector<int> rs;
    vector<int> col;
    vector<float> val;
};

static SparseMat sparsify(const float* P, int n, int m, float cutoff) {
    SparseMat s;
    s.n = n;
    s.m = m;
    s.rs.assign(n + 1, 0);
    size_t cnt = 0;
    for (size_t k = 0; k < (size_t)n * m; k++)
        if (P[k] >= cutoff) cnt++;
    s.col.reserve(cnt);
    s.val.reserve(cnt);
    for (int i = 0; i < n; i++) {
        const float* p = P + (size_t)i * m;
        for (int j = 0; j < m; j++)
            if (p[j] >= cutoff) {
                s.col.push_back(j);
                s.val.push_back(p[j]);
            }
        s.rs[i + 1] = (int)s.col.size();
    }
    return s;
}

static SparseMat transposeSp(const SparseMat& a) {
    SparseMat t;
    t.n = a.m;
    t.m = a.n;
    t.rs.assign(t.n + 1, 0);
    for (int c : a.col) t.rs[c + 1]++;
    for (int i = 0; i < t.n; i++) t.rs[i + 1] += t.rs[i];
    t.col.resize(a.col.size());
    t.val.resize(a.val.size());
    vector<int> fill(t.rs.begin(), t.rs.end() - 1);
    for (int i = 0; i < a.n; i++)
        for (int p = a.rs[i]; p < a.rs[i + 1]; p++) {
            int q = fill[a.col[p]]++;
            t.col[q] = i;
            t.val[q] = a.val[p];
        }
    return t;
}

// ---------------------------------------------------------------- guide tree

struct Tree {
    int nleaf = 0;
    vector<int> left, right, parent;  // nodes 0..nleaf-1 leaves, then internal
    vector<double> height;
    vector<vector<int>> leaves;
    int root = -1;
};

static Tree upgma(const vector<double>& dist, int N) {
    Tree t;
    t.nleaf = N;
    int total = 2 * N - 1;
    t.left.assign(total, -1);
    t.right.assign(total, -1);
    t.parent.assign(total, -1);
    t.height.assign(total, 0.0);
    t.leaves.resize(total);
    vector<double> d(dist);
    vector<int> id(N), sz(N, 1);
    vector<bool> alive(N, true);
    for (int i = 0; i < N; i++) {
        id[i] = i;
        t.leaves[i] = {i};
    }
    int next = N;
    for (int step = 0; step < N - 1; step++) {
        double best = 1e300;
        int bi = -1, bj = -1;
        for (int i = 0; i < N; i++)
            if (alive[i])
                for (int j = i + 1; j < N; j++)
                    if (alive[j] && d[(size_t)i * N + j] < best) {
                        best = d[(size_t)i * N + j];
                        bi = i;
                        bj = j;
                    }
        int node = next++;
        t.left[node] = id[bi];
        t.right[node] = id[bj];
        t.parent[id[bi]] = node;
        t.parent[id[bj]] = node;
        t.height[node] = max(best / 2, max(t.height[id[bi]], t.height[id[bj]]));
        t.leaves[node] = t.leaves[id[bi]];
        t.leaves[node].insert(t.leaves[node].end(), t.leaves[id[bj]].begin(), t.leaves[id[bj]].end());
        for (int k = 0; k < N; k++)
            if (alive[k] && k != bi && k != bj) {
                double nd = (d[(size_t)bi * N + k] * sz[bi] + d[(size_t)bj * N + k] * sz[bj]) / (sz[bi] + sz[bj]);
                d[(size_t)bi * N + k] = d[(size_t)k * N + bi] = nd;
            }
        sz[bi] += sz[bj];
        alive[bj] = false;
        id[bi] = node;
    }
    t.root = next - 1;
    return t;
}

// ClustalW-style weights: each branch length shared among the leaves below it
static vector<double> treeWeights(const Tree& t) {
    int N = t.nleaf;
    vector<double> w(N, 1.0);
    if (N < 3) return w;
    for (int i = 0; i < N; i++) {
        double s = 0;
        int c = i;
        while (t.parent[c] >= 0) {
            int p = t.parent[c];
            double len = max(0.0, t.height[p] - t.height[c]);
            s += len / (double)t.leaves[c].size();
            c = p;
        }
        w[i] = s;
    }
    double sum = 0;
    for (double v : w) sum += v;
    if (!(sum > 1e-9)) return vector<double>(N, 1.0);
    for (double& v : w) v = v * N / sum;
    return w;
}

// ---------------------------------------------------------------- alignment structures

struct Aln {
    vector<int> ids;
    vector<vector<int>> pos;  // pos[k][r] = column of residue r of sequence ids[k]
    int ncols = 0;
};

struct Ctx {
    int N;
    int nthreads;
    const vector<Seq>* seqs;
    vector<SparseMat> sp;  // N*N, ordered pairs
    vector<double> w;   // consistency weights
    vector<double> pw;  // profile-alignment weights
    double gapOpen = 0, gapExt = 0;
    bool freeMatch = false;
    double selfW = 1.0;
    float pcut = 0.f;
    float cprod = 0.f;
    float cprod2 = 0.f;
};

static Aln alignProfiles(const Ctx& cx, const Aln& A, const Aln& B, double* scoreOut = nullptr) {
    const int LA = A.ncols, LB = B.ncols;
    const int N = cx.N;
    const float pcut = cx.pcut;
    vector<float> S((size_t)LA * LB, 0.f);
    {
        // parallel over row blocks of S
        int nblk = min(cx.nthreads, max(1, LA / 16));
        size_t work = 0;
        for (size_t a = 0; a < A.ids.size(); a++)
            for (size_t b = 0; b < B.ids.size(); b++) work += cx.sp[(size_t)A.ids[a] * N + B.ids[b]].col.size();
        if (work < 200000) nblk = 1;
        auto fill = [&](int blk, int) {
            int c0 = (int)((long long)LA * blk / nblk), c1 = (int)((long long)LA * (blk + 1) / nblk);
            for (size_t a = 0; a < A.ids.size(); a++) {
                const vector<int>& pa = A.pos[a];
                int i0 = (int)(lower_bound(pa.begin(), pa.end(), c0) - pa.begin());
                int i1 = (int)(lower_bound(pa.begin(), pa.end(), c1) - pa.begin());
                if (i0 >= i1) continue;
                int ida = A.ids[a];
                for (size_t b = 0; b < B.ids.size(); b++) {
                    int idb = B.ids[b];
                    const SparseMat& mt = cx.sp[(size_t)ida * N + idb];
                    const vector<int>& pb = B.pos[b];
                    float wab = (float)(cx.pw[ida] * cx.pw[idb]);
                    const int* col = mt.col.data();
                    const float* val = mt.val.data();
                    for (int i = i0; i < i1; i++) {
                        float* row = S.data() + (size_t)pa[i] * LB;
                        for (int p = mt.rs[i]; p < mt.rs[i + 1]; p++)
                            if (val[p] >= pcut) row[pb[col[p]]] += wab * val[p];
                    }
                }
            }
        };
        parallel_for(nblk, nblk, fill);
    }
    // gap-aware maximum expected accuracy DP: three states (M: column/column,
    // X: A column against a gap, Y: B column against a gap).  Small affine
    // penalties scaled by column occupancy keep weakly supported residues
    // contiguous with their anchored neighbours; terminal gaps are free.
    double WA = 0, WB = 0;
    for (int id : A.ids) WA += cx.pw[id];
    for (int id : B.ids) WB += cx.pw[id];
    vector<float> goA(LA + 1, 0.f), geA(LA + 1, 0.f), goB(LB + 1, 0.f), geB(LB + 1, 0.f);
    if (cx.gapOpen > 0 || cx.gapExt > 0) {
        vector<double> occ(LA, 0.0);
        for (size_t a = 0; a < A.ids.size(); a++) {
            double w = cx.pw[A.ids[a]];
            for (int c : A.pos[a]) occ[c] += w;
        }
        for (int i = 0; i < LA; i++) {
            goA[i + 1] = (float)(cx.gapOpen * occ[i] * WB);
            geA[i + 1] = (float)(cx.gapExt * occ[i] * WB);
        }
        occ.assign(LB, 0.0);
        for (size_t b = 0; b < B.ids.size(); b++) {
            double w = cx.pw[B.ids[b]];
            for (int c : B.pos[b]) occ[c] += w;
        }
        for (int j = 0; j < LB; j++) {
            goB[j + 1] = (float)(cx.gapOpen * occ[j] * WA);
            geB[j + 1] = (float)(cx.gapExt * occ[j] * WA);
        }
    }
    const float NEG = -1e30f;
    const bool freeMatch = cx.freeMatch;
    vector<uint8_t> tb((size_t)(LA + 1) * (LB + 1), 0);
    vector<float> rows(6 * (size_t)(LB + 1));
    float *Mp = &rows[0], *Xp = &rows[LB + 1], *Yp = &rows[2 * (size_t)(LB + 1)];
    float *Mc = &rows[3 * (size_t)(LB + 1)], *Xc = &rows[4 * (size_t)(LB + 1)], *Yc = &rows[5 * (size_t)(LB + 1)];
    Mp[0] = 0;
    Xp[0] = NEG;
    Yp[0] = NEG;
    for (int j = 1; j <= LB; j++) {
        Mp[j] = NEG;
        Xp[j] = NEG;
        Yp[j] = 0;
        tb[j] = (uint8_t)((j == 1 ? 0 : 2) << 4);
    }
    for (int i = 1; i <= LA; i++) {
        const float* s = S.data() + (size_t)(i - 1) * LB;
        uint8_t* t = &tb[(size_t)i * (LB + 1)];
        Mc[0] = NEG;
        Yc[0] = NEG;
        Xc[0] = 0;
        t[0] = (uint8_t)((i == 1 ? 0 : 1) << 2);
        const float oA = goA[i], eA = geA[i];
        const bool lastRow = (i == LA);
        for (int j = 1; j <= LB; j++) {
            // M
            float bm = Mp[j - 1];
            uint8_t km = 0;
            if (Xp[j - 1] > bm) {
                bm = Xp[j - 1];
                km = 1;
            }
            if (Yp[j - 1] > bm) {
                bm = Yp[j - 1];
                km = 2;
            }
            const float sv = s[j - 1];
            Mc[j] = (sv > 0.f || freeMatch) ? bm + sv : NEG;
            // X (A column i against gap); free once B is exhausted
            const float o = (j == LB) ? 0.f : oA, e = (j == LB) ? 0.f : eA;
            float bx = Mp[j] - o;
            uint8_t kx = 0;
            if (Xp[j] - e > bx) {
                bx = Xp[j] - e;
                kx = 1;
            }
            if (Yp[j] - o > bx) {
                bx = Yp[j] - o;
                kx = 2;
            }
            Xc[j] = bx;
            // Y (B column j against gap); free once A is exhausted
            const float o2 = lastRow ? 0.f : goB[j], e2 = lastRow ? 0.f : geB[j];
            float by = Mc[j - 1] - o2;
            uint8_t ky = 0;
            if (Yc[j - 1] - e2 > by) {
                by = Yc[j - 1] - e2;
                ky = 2;
            }
            if (Xc[j - 1] - o2 > by) {
                by = Xc[j - 1] - o2;
                ky = 1;
            }
            Yc[j] = by;
            t[j] = (uint8_t)(km | (kx << 2) | (ky << 4));
        }
        swap(Mp, Mc);
        swap(Xp, Xc);
        swap(Yp, Yc);
    }
    int st = 0;
    float best = Mp[LB];
    if (Xp[LB] > best) {
        best = Xp[LB];
        st = 1;
    }
    if (Yp[LB] > best) {
        best = Yp[LB];
        st = 2;
    }
    if (scoreOut) *scoreOut = best;
    // traceback
    vector<uint8_t> ops;
    ops.reserve(LA + LB);
    int i = LA, j = LB;
    while (i > 0 || j > 0) {
        uint8_t t = tb[(size_t)i * (LB + 1) + j];
        if (i == 0) st = 2;
        if (j == 0) st = 1;
        ops.push_back((uint8_t)st);
        if (st == 0) {
            st = t & 3;
            i--;
            j--;
        } else if (st == 1) {
            st = (t >> 2) & 3;
            i--;
        } else {
            st = (t >> 4) & 3;
            j--;
        }
    }
    reverse(ops.begin(), ops.end());
    vector<int> mapA(LA), mapB(LB);
    int ca = 0, cb = 0, c = 0;
    for (uint8_t k : ops) {
        if (k == 0) {
            mapA[ca++] = c;
            mapB[cb++] = c;
        } else if (k == 1)
            mapA[ca++] = c;
        else
            mapB[cb++] = c;
        c++;
    }
    Aln R;
    R.ncols = c;
    R.ids = A.ids;
    R.ids.insert(R.ids.end(), B.ids.begin(), B.ids.end());
    R.pos.reserve(R.ids.size());
    for (size_t a = 0; a < A.ids.size(); a++) {
        vector<int> p(A.pos[a].size());
        for (size_t r = 0; r < p.size(); r++) p[r] = mapA[A.pos[a][r]];
        R.pos.push_back(std::move(p));
    }
    for (size_t b = 0; b < B.ids.size(); b++) {
        vector<int> p(B.pos[b].size());
        for (size_t r = 0; r < p.size(); r++) p[r] = mapB[B.pos[b][r]];
        R.pos.push_back(std::move(p));
    }
    return R;
}

// extract the sub-alignment of the members with flag[k]==which, dropping empty columns
static Aln subAln(const Aln& A, const vector<char>& flag, char which) {
    Aln R;
    vector<int> used(A.ncols, 0);
    for (size_t k = 0; k < A.ids.size(); k++)
        if (flag[k] == which)
            for (int c : A.pos[k]) used[c] = 1;
    int c = 0;
    for (int i = 0; i < A.ncols; i++) {
        int u = used[i];
        used[i] = c;
        c += u;
    }
    R.ncols = c;
    for (size_t k = 0; k < A.ids.size(); k++)
        if (flag[k] == which) {
            R.ids.push_back(A.ids[k]);
            vector<int> p(A.pos[k].size());
            for (size_t r = 0; r < p.size(); r++) p[r] = used[A.pos[k][r]];
            R.pos.push_back(std::move(p));
        }
    return R;
}

// ---------------------------------------------------------------- consistency

static void consistency(Ctx& cx, float cutoff, const vector<double>* rel) {
    const int N = cx.N;
    vector<pair<int, int>> pairs;
    for (int x = 0; x < N; x++)
        for (int y = x + 1; y < N; y++) pairs.push_back({x, y});
    vector<SparseMat> nsp(pairs.size());
    double wsum = 0;
    for (double v : cx.w) wsum += v;
    const vector<Seq>& seqs = *cx.seqs;
    // products use only entries >= cprod2 (both factors); the direct term and
    // the output keep everything above the cutoff
    vector<SparseMat> fsp;
    const bool useF = cx.cprod2 > cutoff;
    if (useF) {
        fsp.resize((size_t)N * N);
        const float c2 = cx.cprod2;
        parallel_for(N * N, cx.nthreads, [&](int q, int) {
            const SparseMat& S = cx.sp[q];
            SparseMat& F = fsp[q];
            F.n = S.n;
            F.m = S.m;
            F.rs.assign(S.n + 1, 0);
            size_t cnt = 0;
            for (float v : S.val) cnt += v >= c2;
            F.col.reserve(cnt);
            F.val.reserve(cnt);
            for (int i = 0; i < S.n; i++) {
                for (int p = S.rs[i]; p < S.rs[i + 1]; p++)
                    if (S.val[p] >= c2) {
                        F.col.push_back(S.col[p]);
                        F.val.push_back(S.val[p]);
                    }
                F.rs[i + 1] = (int)F.col.size();
            }
        });
    }
    const vector<SparseMat>& psp = useF ? fsp : cx.sp;
    vector<vector<float>> accs(cx.nthreads);
    parallel_for((int)pairs.size(), cx.nthreads, [&](int pi, int tid) {
        int x = pairs[pi].first, y = pairs[pi].second;
        int n = (int)seqs[x].code.size(), m = (int)seqs[y].code.size();
        vector<float>& acc = accs[tid];
        acc.assign((size_t)n * m, 0.f);
        const SparseMat& D = cx.sp[(size_t)x * N + y];
        const float cprod = cx.cprod;
        const float wd = (float)(cx.selfW * (cx.w[x] + cx.w[y]));
        double denom = wsum + (cx.selfW - 1.0) * (cx.w[x] + cx.w[y]);
        if (rel) {
            // reliability-weighted intermediates: z counts by r(x,z) * r(z,y)
            denom = wd;
            for (int z = 0; z < N; z++)
                if (z != x && z != y) denom += cx.w[z] * (*rel)[(size_t)x * N + z] * (*rel)[(size_t)z * N + y];
        }
        const float inv = (float)(1.0 / denom);
        for (int i = 0; i < n; i++) {
            float* row = acc.data() + (size_t)i * m;
            for (int p = D.rs[i]; p < D.rs[i + 1]; p++) row[D.col[p]] += wd * D.val[p];
        }
        for (int z = 0; z < N; z++) {
            if (z == x || z == y) continue;
            const SparseMat& A = psp[(size_t)x * N + z];
            const SparseMat& B = psp[(size_t)z * N + y];
            if (A.col.empty() || B.col.empty()) continue;
            const float wz = (float)(rel ? cx.w[z] * (*rel)[(size_t)x * N + z] * (*rel)[(size_t)z * N + y] : cx.w[z]);
            if (wz <= 0.f) continue;
            const int* Brs = B.rs.data();
            const int* Bcol = B.col.data();
            const float* Bval = B.val.data();
            for (int i = 0; i < n; i++) {
                float* row = acc.data() + (size_t)i * m;
                for (int p = A.rs[i]; p < A.rs[i + 1]; p++) {
                    if (A.val[p] < cprod) continue;
                    int k = A.col[p];
                    float v1 = A.val[p] * wz;
                    const int q1 = Brs[k + 1];
                    for (int q = Brs[k]; q < q1; q++) row[Bcol[q]] += v1 * Bval[q];
                }
            }
        }
        const float thr = cutoff / inv;
        SparseMat out;
        out.n = n;
        out.m = m;
        out.rs.assign(n + 1, 0);
        size_t cnt = 0;
        const size_t tot = (size_t)n * m;
        for (size_t k = 0; k < tot; k++) cnt += acc[k] >= thr;
        out.col.reserve(cnt);
        out.val.reserve(cnt);
        for (int i = 0; i < n; i++) {
            const float* row = acc.data() + (size_t)i * m;
            for (int j = 0; j < m; j++)
                if (row[j] >= thr) {
                    float v = row[j] * inv;
                    out.col.push_back(j);
                    out.val.push_back(v > 1.f ? 1.f : v);
                }
            out.rs[i + 1] = (int)out.col.size();
        }
        nsp[pi] = std::move(out);
    });
    parallel_for((int)pairs.size(), cx.nthreads, [&](int pi, int) {
        int x = pairs[pi].first, y = pairs[pi].second;
        cx.sp[(size_t)y * N + x] = transposeSp(nsp[pi]);
        cx.sp[(size_t)x * N + y] = std::move(nsp[pi]);
    });
}

// ---------------------------------------------------------------- main

static void writeAln(const string& path, const vector<Seq>& seqs, const Aln& A) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(1);
    }
    vector<int> where(seqs.size(), -1);
    for (size_t k = 0; k < A.ids.size(); k++) where[A.ids[k]] = (int)k;
    string row;
    for (size_t s = 0; s < seqs.size(); s++) {
        row.assign(A.ncols, '-');
        int k = where[s];
        for (size_t r = 0; r < seqs[s].res.size(); r++) row[A.pos[k][r]] = seqs[s].res[r];
        fprintf(f, ">%s\n", seqs[s].header.c_str());
        for (size_t o = 0; o < row.size(); o += 80) {
            fwrite(row.data() + o, 1, min((size_t)80, row.size() - o), f);
            fputc('\n', f);
        }
        if (row.empty()) fputc('\n', f);
    }
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s in.fasta out.afa [threads]\n", argv[0]);
        return 2;
    }
    string inPath = argv[1], outPath = argv[2];
    int nthreads = argc > 3 ? atoi(argv[3]) : 1;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    const bool verbose = envd("PLAIT_VERBOSE", 0) > 0;
    g_t0 = nowSec();

    vector<Seq> seqs = readFasta(inPath);
    const int N = (int)seqs.size();
    if (N == 0) {
        FILE* f = fopen(outPath.c_str(), "w");
        if (f) fclose(f);
        return 0;
    }
    if (N == 1) {
        Aln A;
        A.ids = {0};
        A.pos.resize(1);
        A.pos[0].resize(seqs[0].res.size());
        iota(A.pos[0].begin(), A.pos[0].end(), 0);
        A.ncols = (int)seqs[0].res.size();
        writeAln(outPath, seqs, A);
        return 0;
    }

    // ---- models
    const double beta1 = envd("PLAIT_BETA1", 1.0);
    vector<PairModel> models;
    vector<double> mweights;
    {
        PairModel g = makeModel(beta1, envd("PLAIT_O1", 0.0119511066), envd("PLAIT_E1", 0.3965826333),
                                envd("PLAIT_O2", 0.008008334786), envd("PLAIT_E2", 0.8988758326),
                                envd("PLAIT_IM", 0.6814756989), envd("PLAIT_I1", 8.615339902e-05),
                                envd("PLAIT_I2", 0.1591759622));
        models.push_back(g);
        mweights.push_back(1.0);
    }
    if (getenv("PLAIT_MATFILE")) loadOdds(models[0], getenv("PLAIT_MATFILE"), envd("PLAIT_MATUNIT", 3), beta1);
    if (getenv("PLAIT_MAT2FILE")) {
        PairModel g2 = models[0];
        loadOdds(g2, getenv("PLAIT_MAT2FILE"), envd("PLAIT_MAT2UNIT", 3), envd("PLAIT_MAT2BETA", 1.0));
        models.push_back(g2);
        mweights.push_back(envd("PLAIT_MAT2W", 1.0));
    }
    const double wLocal = envd("PLAIT_WLOCAL", 0.0);
    if (wLocal > 0) {
        PairModel l = makeModel(envd("PLAIT_BETA2", 1.0), envd("PLAIT_LO1", 0.0119511066),
                                envd("PLAIT_LE1", 0.3965826333), envd("PLAIT_LO2", 0.008008334786),
                                envd("PLAIT_LE2", 0.8988758326), 1.0, 0.0, 0.0);
        l.local = true;
        l.localStart = 1.0;
        l.localEnd = 1.0;
        models.push_back(l);
        mweights.push_back(wLocal);
    }
    const double wPF = envd("PLAIT_WPF", 0.0);
    if (wPF > 0) {
        // partition-function style model: single affine gap state, unnormalised weights
        double o = envd("PLAIT_PFO", 0.0123), e = envd("PLAIT_PFE", 0.819);
        PairModel q = makeModel(envd("PLAIT_PFBETA", 0.87), o, e, 0.0, 0.0, 1.0, envd("PLAIT_PFINIT", o), 0.0);
        q.tMM = 1.0;
        q.tIM[0] = 1.0;
        models.push_back(q);
        mweights.push_back(wPF);
    }
    const double wG = envd("PLAIT_WGLOBAL", 1.0);
    mweights[0] = wG;
    float cutoff = (float)envd("PLAIT_CUTOFF", 0.005);
    int consReps = (int)envd("PLAIT_CONS", 2);
    // safety valve for inputs far larger than the intended family sizes: the
    // consistency step is O(N^3) and the sparse matrices O(N^2)
    if (N > 600) {
        consReps = 0;
        cutoff = max(cutoff, 0.05f);
    } else if (N > 250) {
        consReps = min(consReps, 1);
        cutoff = max(cutoff, 0.02f);
    }
    const int refineIters = (int)envd("PLAIT_REFINE", 0);
    const bool useWeights = envd("PLAIT_WEIGHTS", 1) > 0;

    Ctx cx;
    cx.N = N;
    cx.nthreads = nthreads;
    cx.seqs = &seqs;
    cx.sp.resize((size_t)N * N);
    cx.w.assign(N, 1.0);
    cx.gapOpen = envd("PLAIT_GO", 0.2);
    cx.gapExt = envd("PLAIT_GE", 0.0);
    cx.selfW = envd("PLAIT_SELFW", 1.0);
    cx.pcut = (float)envd("PLAIT_PCUT", 0.0);
    cx.cprod = (float)envd("PLAIT_CPROD", 0.0);
    cx.cprod2 = (float)envd("PLAIT_CPROD2", 0.015);
    if (envd("PLAIT_SELFN", 0) > 0) cx.selfW = max(1.0, N / envd("PLAIT_SELFN", 0));
    cx.freeMatch = envd("PLAIT_FREEM", 1) > 0 && cx.gapOpen > 0;

    // ---- all-pairs posteriors
    vector<pair<int, int>> pairs;
    for (int x = 0; x < N; x++)
        for (int y = x + 1; y < N; y++) pairs.push_back({x, y});
    // longest pairs first for better load balance
    sort(pairs.begin(), pairs.end(), [&](const pair<int, int>& a, const pair<int, int>& b) {
        size_t wa = seqs[a.first].code.size() * seqs[a.second].code.size();
        size_t wb = seqs[b.first].code.size() * seqs[b.second].code.size();
        return wa > wb;
    });
    vector<double> dist((size_t)N * N, 0.0);
    double msum = 0;
    for (double v : mweights) msum += v;
    const int profRounds = N > 2 ? (int)envd("PLAIT_PROF", 0) : 0;
    const double profAlpha = envd("PLAIT_ALPHA", 1.0);
    const int distMode = (int)envd("PLAIT_DIST", 1);
    const double crel = envd("PLAIT_CREL", 0.0);
    const double sharpEnv = envd("PLAIT_SHARP", -1.0);  // <0: adaptive
    const double flatMax = envd("PLAIT_FLAT", 0.4);
    const double profMix = envd("PLAIT_PMIX", 0.0);
    vector<SparseMat> raw0;  // raw sequence-sequence posteriors (x<y, indexed like pairs) when mixing
    Tree tree;

    // F == nullptr: sequence-sequence emissions.  Otherwise F[x] holds the
    // posterior-weighted neighbour residue counts of every position of x.
    auto computePosteriors = [&](const vector<vector<float>>* F, const vector<double>* omega) {
        vector<Workspace> wss(nthreads);
        vector<SparseMat> nsp(pairs.size());
        parallel_for((int)pairs.size(), nthreads, [&](int pi, int tid) {
            int x = pairs[pi].first, y = pairs[pi].second;
            int n = (int)seqs[x].code.size(), m = (int)seqs[y].code.size();
            Workspace& ws = wss[tid];
            size_t sz = (size_t)n * m;
            ws.P.assign(sz, 0.f);
            if (!F) {
                if (models.size() == 1) {
                    pairPosterior(models[0], seqs[x].code.data(), n, seqs[y].code.data(), m, ws, ws.P.data());
                } else {
                    ws.P2.resize(sz);
                    for (size_t k = 0; k < models.size(); k++) {
                        pairPosterior(models[k], seqs[x].code.data(), n, seqs[y].code.data(), m, ws, ws.P2.data());
                        float wk = (float)(mweights[k] / msum);
                        for (size_t q = 0; q < sz; q++) ws.P[q] += wk * ws.P2[q] * ws.P2[q];
                    }
                    for (size_t q = 0; q < sz; q++) ws.P[q] = sqrtf(ws.P[q]);
                }
            } else if (n && m) {
                // per-pair profiles, excluding the partner sequence from each
                auto build = [&](int s, int t, vector<double>& prof) {
                    const int len = (int)seqs[s].code.size();
                    prof.assign((size_t)len * NA, 0.0);
                    const float* Fs = (*F)[s].data();
                    const SparseMat& D = cx.sp[(size_t)s * N + t];
                    const uint8_t* tc = seqs[t].code.data();
                    const uint8_t* sc = seqs[s].code.data();
                    const double wt = (*omega)[t];
                    double T = 1.0 - (*omega)[s] - wt;
                    if (T < 1e-6) T = 1e-6;
                    double g[NA];
                    for (int i = 0; i < len; i++) {
                        for (int a = 0; a < NA; a++) g[a] = Fs[(size_t)i * NA + a];
                        for (int p = D.rs[i]; p < D.rs[i + 1]; p++) g[tc[D.col[p]]] -= wt * D.val[p];
                        double mass = 0;
                        for (int a = 0; a < NA; a++) {
                            if (g[a] < 0) g[a] = 0;
                            g[a] /= T;
                            mass += g[a];
                        }
                        g[sc[i]] += profAlpha;
                        double inv = 1.0 / (profAlpha + mass);
                        double* pr = &prof[(size_t)i * NA];
                        for (int a = 0; a < NA; a++) pr[a] = g[a] * inv;
                    }
                };
                build(x, y, ws.px);
                build(y, x, ws.py);
                const int W1 = m + 2;
                ws.qx.assign((size_t)n * NA, 0.0);
                ws.pyt.assign((size_t)NA * W1, 0.0);
                for (int j = 0; j < m; j++)
                    for (int b = 0; b < NA; b++) ws.pyt[(size_t)b * W1 + j + 1] = ws.py[(size_t)j * NA + b];
                for (size_t k = 0; k < models.size(); k++) {
                    const PairModel& md = models[k];
                    for (int i = 0; i < n; i++) {
                        const double* pr = &ws.px[(size_t)i * NA];
                        double* q = &ws.qx[(size_t)i * NA];
                        for (int b = 0; b < NA; b++) q[b] = 0;
                        for (int a = 0; a < NA; a++) {
                            double pa = pr[a];
                            if (pa == 0) continue;
                            for (int b = 0; b < NA; b++) q[b] += pa * md.W[a][b];
                        }
                    }
                    ProfGen g{ws.qx.data(), ws.pyt.data(), W1, m};
                    if (models.size() == 1) {
                        pairPosteriorG(md, g, n, m, ws, ws.P.data());
                    } else {
                        ws.P2.resize(sz);
                        pairPosteriorG(md, g, n, m, ws, ws.P2.data());
                        float wk = (float)(mweights[k] / msum);
                        for (size_t q = 0; q < sz; q++) ws.P[q] += wk * ws.P2[q] * ws.P2[q];
                    }
                }
                if (models.size() > 1)
                    for (size_t q = 0; q < sz; q++) ws.P[q] = sqrtf(ws.P[q]);
                if (profMix > 0 && !raw0.empty()) {
                    const float a1 = (float)(1.0 - profMix), a0 = (float)profMix;
                    for (size_t q = 0; q < sz; q++) ws.P[q] = a1 * ws.P[q] * ws.P[q];
                    const SparseMat& R = raw0[pi];
                    for (int i = 0; i < n; i++)
                        for (int p = R.rs[i]; p < R.rs[i + 1]; p++)
                            ws.P[(size_t)i * m + R.col[p]] += a0 * R.val[p] * R.val[p];
                    for (size_t q = 0; q < sz; q++) ws.P[q] = sqrtf(ws.P[q]);
                }
            }
            double d;
            if (distMode == 0) {
                // expected accuracy of the MEA alignment, relative to the shorter sequence
                float sc = (n && m) ? meaScore(ws.P.data(), n, m, ws) : 0.f;
                d = 1.0 - (double)sc / max(1, min(n, m));
            } else {
                // posterior-weighted mean posterior: insensitive to unalignable flanks
                double s1 = 0, s2 = 0;
                const float* pp = ws.P.data();
                for (int i = 0; i < n; i++) {
                    // eight independent partial sums per row (keeps the loop vectorisable)
                    float a1[8] = {0, 0, 0, 0, 0, 0, 0, 0}, a2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    const float* row = pp + (size_t)i * m;
                    int j = 0;
                    for (; j + 8 <= m; j += 8)
                        for (int k = 0; k < 8; k++) {
                            const float v = row[j + k];
                            a1[k] += v;
                            a2[k] += v * v;
                        }
                    for (; j < m; j++) {
                        a1[0] += row[j];
                        a2[0] += row[j] * row[j];
                    }
                    for (int k = 0; k < 8; k++) {
                        s1 += a1[k];
                        s2 += a2[k];
                    }
                }
                d = s1 > 1e-9 ? 1.0 - s2 / s1 : 1.0;
            }
            if (d < 0) d = 0;
            dist[(size_t)x * N + y] = dist[(size_t)y * N + x] = d;
            nsp[pi] = sparsify(ws.P.data(), n, m, cutoff);
        });
        parallel_for((int)pairs.size(), nthreads, [&](int pi, int) {
            int x = pairs[pi].first, y = pairs[pi].second;
            cx.sp[(size_t)y * N + x] = transposeSp(nsp[pi]);
            if (!F && profRounds > 0 && profMix > 0) raw0[pi] = nsp[pi];
            cx.sp[(size_t)x * N + y] = std::move(nsp[pi]);
        });
    };

    if (profRounds > 0 && profMix > 0) raw0.resize(pairs.size());
    for (int round = 0; round <= profRounds; round++) {
        if (round == 0) {
            computePosteriors(nullptr, nullptr);
        } else {
            // posterior-weighted neighbour profiles from the current (consistency-transformed) matrices
            vector<double> omega(cx.w);
            double ws_ = 0;
            for (double v : omega) ws_ += v;
            for (double& v : omega) v /= ws_;
            vector<vector<float>> F(N);
            parallel_for(N, nthreads, [&](int x, int) {
                const int n = (int)seqs[x].code.size();
                F[x].assign((size_t)n * NA, 0.f);
                for (int z = 0; z < N; z++) {
                    if (z == x) continue;
                    const SparseMat& D = cx.sp[(size_t)x * N + z];
                    const uint8_t* zc = seqs[z].code.data();
                    const float wz = (float)omega[z];
                    for (int i = 0; i < n; i++) {
                        float* f = &F[x][(size_t)i * NA];
                        for (int p = D.rs[i]; p < D.rs[i + 1]; p++) f[zc[D.col[p]]] += wz * D.val[p];
                    }
                }
            });
            computePosteriors(&F, &omega);
        }
        if (getenv("PLAIT_SIMOUT")) {
            double sm = 0;
            for (int x = 0; x < N; x++)
                for (int y = x + 1; y < N; y++) sm += 1.0 - dist[(size_t)x * N + y];
            sm /= max(1, N * (N - 1) / 2);
            FILE* f = fopen((outPath + ".sim").c_str(), "w");
            if (f) {
                fprintf(f, "%.4f %d\n", sm, N);
                fclose(f);
            }
        }
        if (verbose) fprintf(stderr, "[%.2fs] posteriors done (round %d)\n", nowSec() - g_t0, round);
        // ---- flatten the posteriors (P^gamma, gamma < 1) for small, divergent
        // families: with few intermediate sequences the consistency step
        // accumulates little evidence, and weak posteriors need more weight
        {
            double sm = 0;
            for (int x = 0; x < N; x++)
                for (int y = x + 1; y < N; y++) sm += 1.0 - dist[(size_t)x * N + y];
            sm /= max(1, N * (N - 1) / 2);
            double gamma = 1.0;
            if (sharpEnv > 0)
                gamma = sharpEnv;
            else if (N > 2) {
                double fn = (20.0 - N) / 8.0;
                double fs = (0.75 - sm) / 0.15;
                fn = fn < 0 ? 0 : (fn > 1 ? 1 : fn);
                fs = fs < 0 ? 0 : (fs > 1 ? 1 : fs);
                gamma = 1.0 - flatMax * fn * fs;
            }
            if (verbose) fprintf(stderr, "mean similarity %.3f, gamma %.3f\n", sm, gamma);
            if (gamma != 1.0) {
                const float g = (float)gamma;
                parallel_for(N * N, nthreads, [&](int q, int) {
                    for (float& v : cx.sp[q].val) v = powf(v, g);
                });
            }
        }
        {
            // memory guard: peak RSS is roughly 35 bytes per stored posterior, so
            // prune with a higher cutoff when an input is far beyond the intended size
            const double nzLimit = envd("PLAIT_NZLIMIT", 250e6);
            for (int guard = 0; guard < 6; guard++) {
                size_t nz = 0;
                for (const SparseMat& m : cx.sp) nz += m.col.size();
                if (verbose) fprintf(stderr, "raw nnz %.1fM (both orientations), cutoff %.4f\n", nz / 1e6, cutoff);
                if ((double)nz <= nzLimit) break;
                cutoff *= 2;
                cx.cprod2 = max(cx.cprod2, 2 * cutoff);
                const float c = cutoff;
                parallel_for(N * N, nthreads, [&](int q, int) {
                    SparseMat& S = cx.sp[q];
                    int w = 0;
                    for (int i = 0; i < S.n; i++) {
                        const int p0 = S.rs[i], p1 = S.rs[i + 1];
                        S.rs[i] = w;
                        for (int p = p0; p < p1; p++)
                            if (S.val[p] >= c) {
                                S.col[w] = S.col[p];
                                S.val[w] = S.val[p];
                                w++;
                            }
                    }
                    if (S.n > 0 || !S.rs.empty()) S.rs[S.n] = w;
                    S.col.resize(w);
                    S.val.resize(w);
                    S.col.shrink_to_fit();
                    S.val.shrink_to_fit();
                });
            }
        }
        // ---- guide tree and weights
        tree = upgma(dist, N);
        if (useWeights) cx.w = treeWeights(tree);
        // ---- consistency
        vector<double> rel;
        if (crel > 0) {
            rel.resize((size_t)N * N);
            for (size_t q = 0; q < rel.size(); q++) rel[q] = pow(max(0.0, 1.0 - dist[q]), crel);
        }
        for (int r = 0; r < consReps && N > 2; r++) consistency(cx, cutoff, crel > 0 ? &rel : nullptr);
        if (verbose) {
            size_t nz = 0;
            for (const SparseMat& m : cx.sp) nz += m.col.size();
            fprintf(stderr, "transformed nnz %.1fM (both orientations)\n", nz / 1e6);
        }
        if (verbose) fprintf(stderr, "[%.2fs] consistency done\n", nowSec() - g_t0);
    }
    raw0.clear();
    if (getenv("PLAIT_DUMPA") && getenv("PLAIT_DUMPB")) {
        int a = atoi(getenv("PLAIT_DUMPA")), b = atoi(getenv("PLAIT_DUMPB"));
        const SparseMat& D = cx.sp[(size_t)a * N + b];
        fprintf(stderr, "dump %s vs %s (w %.3f %.3f)\n", seqs[a].header.c_str(), seqs[b].header.c_str(), cx.w[a], cx.w[b]);
        for (int i = 0; i < D.n; i++) {
            fprintf(stderr, "%4d %c:", i, seqs[a].res[i]);
            for (int p = D.rs[i]; p < D.rs[i + 1]; p++)
                if (D.val[p] >= 0.03) fprintf(stderr, " %d%c=%.2f", D.col[p], seqs[b].res[D.col[p]], D.val[p]);
            fprintf(stderr, "\n");
        }
    }

    // ---- scale the profile gap penalties to the typical posterior magnitude
    if (envd("PLAIT_GOADAPT", 1) > 0 && N > 1) {
        double tot = 0, cnt = 0;
        for (int x = 0; x < N; x++)
            for (int y = 0; y < N; y++) {
                if (x == y) continue;
                const SparseMat& D = cx.sp[(size_t)x * N + y];
                for (int i = 0; i < D.n; i++) {
                    float mx = 0;
                    for (int p = D.rs[i]; p < D.rs[i + 1]; p++) mx = max(mx, D.val[p]);
                    tot += mx;
                }
                cnt += min(D.n, D.m);
            }
        double sc = cnt > 0 ? tot / cnt : 1.0;
        if (sc > 1) sc = 1;
        if (verbose) fprintf(stderr, "posterior scale %.3f\n", sc);
        cx.gapOpen *= sc;
        cx.gapExt *= sc;
    }
    // ---- progressive alignment
    const int pwMode = (int)envd("PLAIT_PW", 2);
    cx.pw = pwMode >= 1 ? cx.w : vector<double>(N, 1.0);
    vector<Aln> nodeAln(2 * N - 1);
    for (int i = 0; i < N; i++) {
        nodeAln[i].ids = {i};
        nodeAln[i].pos.resize(1);
        nodeAln[i].pos[0].resize(seqs[i].res.size());
        iota(nodeAln[i].pos[0].begin(), nodeAln[i].pos[0].end(), 0);
        nodeAln[i].ncols = (int)seqs[i].res.size();
    }
    for (int node = N; node < 2 * N - 1; node++) {
        nodeAln[node] = alignProfiles(cx, nodeAln[tree.left[node]], nodeAln[tree.right[node]]);
        if (verbose) {
            fprintf(stderr, "join h=%.3f [", tree.height[node]);
            for (int id : nodeAln[tree.left[node]].ids) fprintf(stderr, " %.10s(%d)", seqs[id].header.c_str(), (int)seqs[id].res.size());
            fprintf(stderr, " ] + [");
            for (int id : nodeAln[tree.right[node]].ids) fprintf(stderr, " %.10s(%d)", seqs[id].header.c_str(), (int)seqs[id].res.size());
            fprintf(stderr, " ]\n");
        }
        if (getenv("PLAIT_TRACK")) {
            int T = atoi(getenv("PLAIT_TRACK")), r0 = atoi(getenv("PLAIT_R0")), r1 = atoi(getenv("PLAIT_R1"));
            const Aln& R = nodeAln[node];
            for (size_t k = 0; k < R.ids.size(); k++)
                if (R.ids[k] == T) {
                    int c0 = R.pos[k][r0], c1 = R.pos[k][min(r1, (int)R.pos[k].size() - 1)];
                    fprintf(stderr, "--- join node %d (%d + %d seqs) cols %d..%d of %d\n", node,
                            (int)nodeAln[tree.left[node]].ids.size(), (int)nodeAln[tree.right[node]].ids.size(), c0, c1, R.ncols);
                    for (size_t q = 0; q < R.ids.size(); q++) {
                        string row(c1 - c0 + 1, '-');
                        for (size_t r = 0; r < R.pos[q].size(); r++)
                            if (R.pos[q][r] >= c0 && R.pos[q][r] <= c1) row[R.pos[q][r] - c0] = seqs[R.ids[q]].res[r];
                        fprintf(stderr, "%s %.12s\n", row.c_str(), seqs[R.ids[q]].header.c_str());
                    }
                }
        }
        nodeAln[tree.left[node]] = Aln();
        nodeAln[tree.right[node]] = Aln();
    }
    Aln cur = std::move(nodeAln[tree.root]);
    if (verbose) fprintf(stderr, "[%.2fs] progressive done, %d cols\n", nowSec() - g_t0, cur.ncols);

    // ---- iterative refinement
    cx.pw = pwMode >= 2 ? cx.w : vector<double>(N, 1.0);
    if (N > 2 && refineIters > 0) {
        vector<int> where(N);
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        auto rnd = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };
        // candidate bipartitions: tree edges (leaf edges = leave-one-out), then random
        const int rmode = (int)envd("PLAIT_RMODE", 7);
        vector<vector<int>> splits;
        for (int node = 0; node < 2 * N - 1; node++) {
            if (node == tree.root) continue;
            if (tree.parent[node] == tree.root && node == tree.right[tree.root]) continue;  // same split as sibling
            bool leaf = node < N;
            if (leaf && !(rmode & 1)) continue;
            if (!leaf && !(rmode & 2)) continue;
            splits.push_back(tree.leaves[node]);
        }
        int nTree = (int)splits.size();
        int total = max(refineIters, 0);
        const int treePasses = (rmode & 4) ? 2 : 1000000;
        for (int it = 0; it < total; it++) {
            for (size_t k = 0; k < cur.ids.size(); k++) where[cur.ids[k]] = (int)k;
            vector<char> flag(N, 0);
            if (nTree > 0 && it / nTree < treePasses) {
                for (int s : splits[it % nTree]) flag[where[s]] = 1;
            } else if (rmode & 4) {
                int cnt = 0;
                for (int k = 0; k < N; k++) {
                    flag[k] = (char)(rnd() >> 33 & 1);
                    cnt += flag[k];
                }
                if (cnt == 0 || cnt == N) continue;
            } else
                break;
            Aln A = subAln(cur, flag, 1), B = subAln(cur, flag, 0);
            cur = alignProfiles(cx, A, B);
        }
    }
    if (verbose) fprintf(stderr, "[%.2fs] refinement done, %d cols\n", nowSec() - g_t0, cur.ncols);

    writeAln(outPath, seqs, cur);
    return 0;
}
