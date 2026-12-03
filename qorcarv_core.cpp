#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define QORCARV_API extern "C" EMSCRIPTEN_KEEPALIVE
#else
#include <chrono>
#include <fstream>
#define QORCARV_API extern "C"
#endif

namespace qorcarv {

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3() = default;
    Vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(const Vec3& a) {
    float l = length(a);
    return (l > 1e-8f) ? a * (1.0f / l) : Vec3(0.0f, 1.0f, 0.0f);
}

struct QEF {
    float ata[6] = {0, 0, 0, 0, 0, 0};
    Vec3 atb{0, 0, 0};
    Vec3 massPoint{0, 0, 0};
    int count = 0;

    void add(const Vec3& p, const Vec3& n_in) {
        Vec3 n = normalize(n_in);
        ata[0] += n.x * n.x;
        ata[1] += n.x * n.y;
        ata[2] += n.x * n.z;
        ata[3] += n.y * n.y;
        ata[4] += n.y * n.z;
        ata[5] += n.z * n.z;
        float d = dot(n, p);
        atb.x += n.x * d;
        atb.y += n.y * d;
        atb.z += n.z * d;
        massPoint += p;
        count++;
    }

    Vec3 solve(const Vec3& cmin, const Vec3& cmax) const {
        if (count == 0) return (cmin + cmax) * 0.5f;
        Vec3 mp = massPoint * (1.0f / static_cast<float>(count));

        double A[3][3] = {
            {ata[0], ata[1], ata[2]},
            {ata[1], ata[3], ata[4]},
            {ata[2], ata[4], ata[5]}
        };
        double b[3] = {
            atb.x - (A[0][0] * mp.x + A[0][1] * mp.y + A[0][2] * mp.z),
            atb.y - (A[1][0] * mp.x + A[1][1] * mp.y + A[1][2] * mp.z),
            atb.z - (A[2][0] * mp.x + A[2][1] * mp.y + A[2][2] * mp.z)
        };

        double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        double D[3][3];
        std::memcpy(D, A, sizeof(D));

        for (int iter = 0; iter < 16; ++iter) {
            int p = 0, q = 1;
            double maxv = std::fabs(D[0][1]);
            if (std::fabs(D[0][2]) > maxv) { p = 0; q = 2; maxv = std::fabs(D[0][2]); }
            if (std::fabs(D[1][2]) > maxv) { p = 1; q = 2; maxv = std::fabs(D[1][2]); }
            if (maxv < 1e-10) break;

            double diff = D[q][q] - D[p][p];
            double t = 0.0;
            if (std::fabs(D[p][q]) < std::fabs(diff) * 1e-18) {
                t = D[p][q] / diff;
            } else {
                double phi = diff / (2.0 * D[p][q]);
                t = 1.0 / (std::fabs(phi) + std::sqrt(phi * phi + 1.0));
                if (phi < 0.0) t = -t;
            }
            double c = 1.0 / std::sqrt(1.0 + t * t);
            double s = t * c;
            double tau = s / (1.0 + c);
            double h = t * D[p][q];
            D[p][p] -= h;
            D[q][q] += h;
            D[p][q] = D[q][p] = 0.0;

            for (int r = 0; r < 3; ++r) {
                if (r != p && r != q) {
                    double drp = D[r][p], drq = D[r][q];
                    D[r][p] = D[p][r] = drp - s * (drq + tau * drp);
                    D[r][q] = D[q][r] = drq + s * (drp - tau * drq);
                }
                double vrp = V[r][p], vrq = V[r][q];
                V[r][p] = vrp - s * (vrq + tau * vrp);
                V[r][q] = vrq + s * (vrp - tau * vrq);
            }
        }

        double maxEig = std::max({std::fabs(D[0][0]), std::fabs(D[1][1]), std::fabs(D[2][2])});
        double thresh = std::max(1e-3, maxEig * 0.05);
        double dx[3] = {0, 0, 0};
        for (int i = 0; i < 3; ++i) {
            double eig = D[i][i];
            if (eig > thresh) {
                double proj = V[0][i] * b[0] + V[1][i] * b[1] + V[2][i] * b[2];
                double scale = proj / eig;
                dx[0] += V[0][i] * scale;
                dx[1] += V[1][i] * scale;
                dx[2] += V[2][i] * scale;
            }
        }

        Vec3 res{
            mp.x + static_cast<float>(dx[0]),
            mp.y + static_cast<float>(dx[1]),
            mp.z + static_cast<float>(dx[2])
        };

        float margin = (cmax.x - cmin.x) * 0.05f;
        if (res.x < cmin.x - margin || res.x > cmax.x + margin ||
            res.y < cmin.y - margin || res.y > cmax.y + margin ||
            res.z < cmin.z - margin || res.z > cmax.z + margin) {
            res.x = std::clamp(res.x, cmin.x, cmax.x);
            res.y = std::clamp(res.y, cmin.y, cmax.y);
            res.z = std::clamp(res.z, cmin.z, cmax.z);
        }
        return res;
    }
};

struct Mesh {
    std::vector<Vec3> verts;
    std::vector<Vec3> normals;
    std::vector<Vec3> colors;
    std::vector<std::array<uint32_t, 3>> tris;

    void clear() {
        verts.clear(); normals.clear(); colors.clear(); tris.clear();
    }
    void recomputeNormals() {
        normals.assign(verts.size(), Vec3{0, 0, 0});
        for (const auto& t : tris) {
            Vec3 e1 = verts[t[1]] - verts[t[0]];
            Vec3 e2 = verts[t[2]] - verts[t[0]];
            Vec3 fn = cross(e1, e2);
            normals[t[0]] += fn;
            normals[t[1]] += fn;
            normals[t[2]] += fn;
        }
        for (auto& n : normals) n = normalize(n);
    }
};

struct MeshAudit {
    size_t verts = 0;
    size_t tris = 0;
    size_t edges = 0;
    size_t boundaryEdges = 0;
    size_t nonManifoldEdges = 0;
    int eulerChar = 0;
};

inline uint64_t packKey(int x, int y, int z) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 42) |
           (static_cast<uint64_t>(static_cast<uint32_t>(y)) << 21) |
           static_cast<uint64_t>(static_cast<uint32_t>(z));
}

inline uint64_t edgeKey(uint32_t a, uint32_t b) {
    uint32_t lo = std::min(a, b), hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

struct CornerVal {
    float sdf = 1.0f;
    float weight = 0.0f;
    Vec3 color{0.82f, 0.84f, 0.88f};
};

class SparseMDCGrid {
public:
    int res;
    Vec3 bmin, bmax;
    float step;
    std::unordered_map<uint64_t, CornerVal> corners;

    SparseMDCGrid(int resolution = 96, Vec3 minB = {-1.3f, -1.3f, -1.3f}, Vec3 maxB = {1.3f, 1.3f, 1.3f})
        : res(resolution), bmin(minB), bmax(maxB), step((maxB.x - minB.x) / static_cast<float>(resolution)) {}

    Vec3 cornerPos(int x, int y, int z) const {
        return {bmin.x + x * step, bmin.y + y * step, bmin.z + z * step};
    }

    void sampleImplicitSparse(const std::function<float(const Vec3&)>& sdfFn,
                              const std::function<Vec3(const Vec3&)>& colorFn) {
        corners.clear();
        float band = step * 2.2f;
        int coarse = std::max(8, res / 8);
        int block = std::max(1, res / coarse);
        float blockDiag = step * block * 1.75f;

        for (int bz = 0; bz < coarse; ++bz) {
            for (int by = 0; by < coarse; ++by) {
                for (int bx = 0; bx < coarse; ++bx) {
                    Vec3 center = cornerPos(bx * block + block / 2, by * block + block / 2, bz * block + block / 2);
                    if (std::fabs(sdfFn(center)) > blockDiag + band) continue;

                    int x0 = bx * block, x1 = std::min(res, x0 + block);
                    int y0 = by * block, y1 = std::min(res, y0 + block);
                    int z0 = bz * block, z1 = std::min(res, z0 + block);
                    for (int z = z0; z <= z1; ++z) {
                        for (int y = y0; y <= y1; ++y) {
                            for (int x = x0; x <= x1; ++x) {
                                uint64_t k = packKey(x, y, z);
                                if (corners.find(k) != corners.end()) continue;
                                Vec3 p = cornerPos(x, y, z);
                                float d = sdfFn(p);
                                if (std::fabs(d) <= band) {
                                    corners[k] = {d, 1.0f, colorFn(p)};
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    struct CameraView {
        int W, H;
        float fx, fy, cx, cy;
        Vec3 camPos, right, up, forward;
        std::vector<float> depth;
        std::vector<Vec3> rgb;
    };

    void fuseCameraViews(const std::vector<CameraView>& views) {
        corners.clear();
        if (views.empty()) return;
        float mu = step * 3.0f;
        int coarse = std::max(8, res / 8);
        int block = std::max(1, res / coarse);

        auto evalPoint = [&](const Vec3& p, float& outSdf, float& outW, Vec3& outCol) -> bool {
            float sumSdf = 0.0f, sumW = 0.0f;
            Vec3 sumCol{0, 0, 0};
            for (const auto& vw : views) {
                Vec3 rel = p - vw.camPos;
                float cz = dot(rel, vw.forward);
                if (cz <= 0.1f) continue;
                float cxp = dot(rel, vw.right);
                float cyp = dot(rel, vw.up);
                float u = vw.fx * (cxp / cz) + vw.cx;
                float v = vw.fy * (-cyp / cz) + vw.cy;
                int iu = static_cast<int>(std::round(u));
                int iv = static_cast<int>(std::round(v));
                if (iu < 0 || iu >= vw.W || iv < 0 || iv >= vw.H) continue;
                float d = vw.depth[iv * vw.W + iu];
                if (d <= 0.0f) {
                    sumSdf += mu * 0.5f;
                    sumW += 0.5f;
                    continue;
                }
                float eta = d - cz;
                if (eta < -mu) continue;
                float tsdf = std::clamp(eta, -mu, mu);
                float w = 1.0f;
                sumSdf += tsdf * w;
                sumW += w;
                if (std::fabs(eta) <= mu) {
                    sumCol += vw.rgb[iv * vw.W + iu] * w;
                }
            }
            if (sumW <= 0.0f) return false;
            outSdf = sumSdf / sumW;
            outW = sumW;
            outCol = (length(sumCol) > 1e-5f) ? sumCol * (1.0f / sumW) : Vec3(0.8f, 0.82f, 0.86f);
            return true;
        };

        for (int bz = 0; bz < coarse; ++bz) {
            for (int by = 0; by < coarse; ++by) {
                for (int bx = 0; bx < coarse; ++bx) {
                    int x0 = bx * block, x1 = std::min(res, x0 + block);
                    int y0 = by * block, y1 = std::min(res, y0 + block);
                    int z0 = bz * block, z1 = std::min(res, z0 + block);

                    bool maybeNear = false;
                    for (int dz = 0; dz <= 1 && !maybeNear; ++dz) {
                        for (int dy = 0; dy <= 1 && !maybeNear; ++dy) {
                            for (int dx = 0; dx <= 1 && !maybeNear; ++dx) {
                                float sd = 1.0f, w = 0.0f;
                                Vec3 col;
                                if (evalPoint(cornerPos(dx ? x1 : x0, dy ? y1 : y0, dz ? z1 : z0), sd, w, col)) {
                                    if (sd < mu * 0.99f) maybeNear = true;
                                }
                            }
                        }
                    }
                    if (!maybeNear) continue;

                    for (int z = z0; z <= z1; ++z) {
                        for (int y = y0; y <= y1; ++y) {
                            for (int x = x0; x <= x1; ++x) {
                                uint64_t k = packKey(x, y, z);
                                if (corners.find(k) != corners.end()) continue;
                                float sd = 1.0f, w = 0.0f;
                                Vec3 col;
                                if (evalPoint(cornerPos(x, y, z), sd, w, col) && std::fabs(sd) <= mu) {
                                    corners[k] = {sd, w, col};
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    float getSdf(int x, int y, int z, bool& found) const {
        auto it = corners.find(packKey(x, y, z));
        if (it == corners.end()) { found = false; return 1.0f; }
        found = true;
        return it->second.sdf;
    }

    Vec3 getColor(int x, int y, int z) const {
        auto it = corners.find(packKey(x, y, z));
        return (it != corners.end()) ? it->second.color : Vec3(0.8f, 0.82f, 0.86f);
    }

    Vec3 estimateNormal(const Vec3& p, const std::function<float(const Vec3&)>& exactSdf) const {
        if (exactSdf) {
            float e = step * 0.25f;
            float dx = exactSdf({p.x + e, p.y, p.z}) - exactSdf({p.x - e, p.y, p.z});
            float dy = exactSdf({p.x, p.y + e, p.z}) - exactSdf({p.x, p.y - e, p.z});
            float dz = exactSdf({p.x, p.y, p.z + e}) - exactSdf({p.x, p.y, p.z - e});
            return normalize({dx, dy, dz});
        }
        float gx = (p.x - bmin.x) / step;
        float gy = (p.y - bmin.y) / step;
        float gz = (p.z - bmin.z) / step;
        int ix = std::clamp(static_cast<int>(std::round(gx)), 1, res - 1);
        int iy = std::clamp(static_cast<int>(std::round(gy)), 1, res - 1);
        int iz = std::clamp(static_cast<int>(std::round(gz)), 1, res - 1);
        bool f1, f2;
        float dx = getSdf(ix + 1, iy, iz, f1) - getSdf(ix - 1, iy, iz, f2);
        float dy = getSdf(ix, iy + 1, iz, f1) - getSdf(ix, iy - 1, iz, f2);
        float dz = getSdf(ix, iy, iz + 1, f1) - getSdf(ix, iy, iz - 1, f2);
        return normalize({dx, dy, dz});
    }

    Mesh extractManifoldDC(const std::function<float(const Vec3&)>& exactSdf = nullptr) const {
        static constexpr int C_OFF[8][3] = {
            {0,0,0},{1,0,0},{0,1,0},{1,1,0},
            {0,0,1},{1,0,1},{0,1,1},{1,1,1}
        };
        static constexpr int E_CORNERS[12][2] = {
            {0,1},{2,3},{4,5},{6,7},
            {0,2},{1,3},{4,6},{5,7},
            {0,4},{1,5},{2,6},{3,7}
        };
        static constexpr int F_EDGES[6][4] = {
            {0, 1, 4, 5}, {2, 3, 6, 7},
            {0, 2, 8, 9}, {1, 3, 10, 11},
            {4, 6, 8, 10}, {5, 7, 9, 11}
        };

        std::unordered_map<uint64_t, std::array<int32_t, 12>> cellEdgeToVert;
        Mesh mesh;

        std::unordered_map<uint64_t, uint8_t> visitedCells;
        for (const auto& kv : corners) {
            int cx0 = static_cast<int>((kv.first >> 42) & 0x1FFFFF);
            int cy0 = static_cast<int>((kv.first >> 21) & 0x1FFFFF);
            int cz0 = static_cast<int>(kv.first & 0x1FFFFF);
            for (int dz = -1; dz <= 0; ++dz) {
                for (int dy = -1; dy <= 0; ++dy) {
                    for (int dx = -1; dx <= 0; ++dx) {
                        int x = cx0 + dx, y = cy0 + dy, z = cz0 + dz;
                        if (x < 0 || y < 0 || z < 0 || x >= res || y >= res || z >= res) continue;
                        uint64_t ck = packKey(x, y, z);
                        if (visitedCells.find(ck) != visitedCells.end()) continue;
                        visitedCells[ck] = 1;

                        float cv[8];
                        bool allFound = true;
                        int mask = 0;
                        for (int c = 0; c < 8; ++c) {
                            bool f = false;
                            cv[c] = getSdf(x + C_OFF[c][0], y + C_OFF[c][1], z + C_OFF[c][2], f);
                            if (!f) { allFound = false; break; }
                            if (cv[c] < 0.0f) mask |= (1 << c);
                        }
                        if (!allFound || mask == 0 || mask == 255) continue;

                        bool activeEdge[12] = {false};
                        Vec3 hitPos[12], hitNrm[12], hitCol[12];
                        for (int e = 0; e < 12; ++e) {
                            int c0 = E_CORNERS[e][0], c1 = E_CORNERS[e][1];
                            if ((cv[c0] < 0.0f) == (cv[c1] < 0.0f)) continue;
                            activeEdge[e] = true;
                            float t = cv[c0] / (cv[c0] - cv[c1]);
                            t = std::clamp(t, 0.0f, 1.0f);
                            Vec3 p0 = cornerPos(x + C_OFF[c0][0], y + C_OFF[c0][1], z + C_OFF[c0][2]);
                            Vec3 p1 = cornerPos(x + C_OFF[c1][0], y + C_OFF[c1][1], z + C_OFF[c1][2]);
                            Vec3 p = p0 + (p1 - p0) * t;
                            if (exactSdf) {
                                float lo = 0.0f, hi = 1.0f;
                                float vlo = cv[c0];
                                for (int bi = 0; bi < 6; ++bi) {
                                    float mid = 0.5f * (lo + hi);
                                    float vm = exactSdf(p0 + (p1 - p0) * mid);
                                    if ((vm < 0.0f) == (vlo < 0.0f)) lo = mid; else hi = mid;
                                }
                                p = p0 + (p1 - p0) * (0.5f * (lo + hi));
                            }
                            hitPos[e] = p;
                            hitNrm[e] = estimateNormal(p, exactSdf);
                            Vec3 col0 = getColor(x + C_OFF[c0][0], y + C_OFF[c0][1], z + C_OFF[c0][2]);
                            Vec3 col1 = getColor(x + C_OFF[c1][0], y + C_OFF[c1][1], z + C_OFF[c1][2]);
                            hitCol[e] = col0 * (1.0f - t) + col1 * t;
                        }

                        int comp[12];
                        std::fill(std::begin(comp), std::end(comp), -1);
                        int numComp = 0;
                        for (int e = 0; e < 12; ++e) {
                            if (!activeEdge[e] || comp[e] != -1) continue;
                            int cid = numComp++;
                            std::vector<int> q = {e};
                            comp[e] = cid;
                            while (!q.empty()) {
                                int cur = q.back(); q.pop_back();
                                for (int f = 0; f < 6; ++f) {
                                    bool onFace = false;
                                    for (int k = 0; k < 4; ++k) if (F_EDGES[f][k] == cur) onFace = true;
                                    if (!onFace) continue;
                                    int activeOnFace[4], cnt = 0;
                                    for (int k = 0; k < 4; ++k) {
                                        if (activeEdge[F_EDGES[f][k]]) activeOnFace[cnt++] = F_EDGES[f][k];
                                    }
                                    if (cnt == 2) {
                                        int nb = (activeOnFace[0] == cur) ? activeOnFace[1] : activeOnFace[0];
                                        if (comp[nb] == -1) { comp[nb] = cid; q.push_back(nb); }
                                    } else if (cnt == 4) {
                                        for (int k = 0; k < 4; ++k) {
                                            int nb = activeOnFace[k];
                                            if (nb == cur || comp[nb] != -1) continue;
                                            int a0 = E_CORNERS[cur][0], a1 = E_CORNERS[cur][1];
                                            int b0 = E_CORNERS[nb][0], b1 = E_CORNERS[nb][1];
                                            int negA = (cv[a0] < 0.0f) ? a0 : a1;
                                            int negB = (cv[b0] < 0.0f) ? b0 : b1;
                                            if (negA == negB) { comp[nb] = cid; q.push_back(nb); }
                                        }
                                    }
                                }
                            }
                        }

                        std::array<int32_t, 12> mapArr;
                        mapArr.fill(-1);
                        Vec3 cmin = cornerPos(x, y, z);
                        Vec3 cmax = cornerPos(x + 1, y + 1, z + 1);
                        for (int cid = 0; cid < numComp; ++cid) {
                            QEF qef;
                            Vec3 nsum{0, 0, 0}, csum{0, 0, 0};
                            int ecnt = 0;
                            for (int e = 0; e < 12; ++e) {
                                if (comp[e] == cid) {
                                    qef.add(hitPos[e], hitNrm[e]);
                                    nsum += hitNrm[e];
                                    csum += hitCol[e];
                                    ecnt++;
                                }
                            }
                            uint32_t vid = static_cast<uint32_t>(mesh.verts.size());
                            mesh.verts.push_back(qef.solve(cmin, cmax));
                            mesh.normals.push_back(normalize(nsum));
                            mesh.colors.push_back(csum * (1.0f / static_cast<float>(std::max(1, ecnt))));
                            for (int e = 0; e < 12; ++e) if (comp[e] == cid) mapArr[e] = static_cast<int32_t>(vid);
                        }
                        cellEdgeToVert[ck] = mapArr;
                    }
                }
            }
        }

        auto getVert = [&](int x, int y, int z, int localEdge) -> int32_t {
            auto it = cellEdgeToVert.find(packKey(x, y, z));
            return (it == cellEdgeToVert.end()) ? -1 : it->second[localEdge];
        };

        for (const auto& kv : cellEdgeToVert) {
            int x = static_cast<int>((kv.first >> 42) & 0x1FFFFF);
            int y = static_cast<int>((kv.first >> 21) & 0x1FFFFF);
            int z = static_cast<int>(kv.first & 0x1FFFFF);
            bool f0, f1;
            float s0 = getSdf(x, y, z, f0);
            if (!f0) continue;

            if (y > 0 && z > 0) {
                float sx = getSdf(x + 1, y, z, f1);
                if (f1 && (s0 < 0.0f) != (sx < 0.0f)) {
                    int32_t v0 = getVert(x, y, z, 0);
                    int32_t v1 = getVert(x, y - 1, z, 1);
                    int32_t v2 = getVert(x, y - 1, z - 1, 3);
                    int32_t v3 = getVert(x, y, z - 1, 2);
                    if (v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0) {
                        if (s0 < 0.0f) {
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v3), static_cast<uint32_t>(v2)});
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v2), static_cast<uint32_t>(v1)});
                        } else {
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), static_cast<uint32_t>(v2)});
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v2), static_cast<uint32_t>(v3)});
                        }
                    }
                }
            }
            if (x > 0 && z > 0) {
                float sy = getSdf(x, y + 1, z, f1);
                if (f1 && (s0 < 0.0f) != (sy < 0.0f)) {
                    int32_t v0 = getVert(x, y, z, 4);
                    int32_t v1 = getVert(x, y, z - 1, 6);
                    int32_t v2 = getVert(x - 1, y, z - 1, 7);
                    int32_t v3 = getVert(x - 1, y, z, 5);
                    if (v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0) {
                        if (s0 < 0.0f) {
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v3), static_cast<uint32_t>(v2)});
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v2), static_cast<uint32_t>(v1)});
                        } else {
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), static_cast<uint32_t>(v2)});
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v2), static_cast<uint32_t>(v3)});
                        }
                    }
                }
            }
            if (x > 0 && y > 0) {
                float sz = getSdf(x, y, z + 1, f1);
                if (f1 && (s0 < 0.0f) != (sz < 0.0f)) {
                    int32_t v0 = getVert(x, y, z, 8);
                    int32_t v1 = getVert(x - 1, y, z, 9);
                    int32_t v2 = getVert(x - 1, y - 1, z, 11);
                    int32_t v3 = getVert(x, y - 1, z, 10);
                    if (v0 >= 0 && v1 >= 0 && v2 >= 0 && v3 >= 0) {
                        if (s0 < 0.0f) {
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v3), static_cast<uint32_t>(v2)});
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v2), static_cast<uint32_t>(v1)});
                        } else {
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), static_cast<uint32_t>(v2)});
                            mesh.tris.push_back({static_cast<uint32_t>(v0), static_cast<uint32_t>(v2), static_cast<uint32_t>(v3)});
                        }
                    }
                }
            }
        }
        return mesh;
    }
};

// 1-Photo Watertight 2-Manifold Depth-to-Solid Mesh Builder
// Takes normalized depth [0..1] (larger = closer) + RGBA image, removes background <= bgThreshold,
// resolves checkerboard pinches so every edge has degree 2, and stitches front + side skirt + back cap.
Mesh buildSingleViewSolid(int W, int H, const float* depth, const uint8_t* rgba,
                          float depthScale, float backThickness, float bgThreshold) {
    Mesh mesh;
    if (W < 2 || H < 2 || !depth) return mesh;

    int qW = W - 1, qH = H - 1;
    std::vector<uint8_t> active(static_cast<size_t>(qW * qH), 0);
    for (int y = 0; y < qH; ++y) {
        for (int x = 0; x < qW; ++x) {
            float d00 = depth[y * W + x];
            float d10 = depth[y * W + (x + 1)];
            float d01 = depth[(y + 1) * W + x];
            float d11 = depth[(y + 1) * W + (x + 1)];
            float avg = 0.25f * (d00 + d10 + d01 + d11);
            if (avg > bgThreshold) active[y * qW + x] = 1;
        }
    }

    // Eliminate checkerboard pinches so every vertical corner edge has degree 2 (guaranteed 2-manifold)
    for (int pass = 0; pass < 8; ++pass) {
        bool changed = false;
        for (int y = 0; y < qH - 1; ++y) {
            for (int x = 0; x < qW - 1; ++x) {
                uint8_t a = active[y * qW + x];
                uint8_t b = active[y * qW + (x + 1)];
                uint8_t c = active[(y + 1) * qW + x];
                uint8_t d = active[(y + 1) * qW + (x + 1)];
                if (a && d && !b && !c) { active[y * qW + (x + 1)] = 1; changed = true; }
                else if (b && c && !a && !d) { active[y * qW + x] = 1; changed = true; }
            }
        }
        if (!changed) break;
    }

    auto isActive = [&](int x, int y) -> bool {
        if (x < 0 || y < 0 || x >= qW || y >= qH) return false;
        return active[y * qW + x] != 0;
    };

    float minD = 1e9f, maxD = -1e9f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            bool used = isActive(x, y) || isActive(x - 1, y) || isActive(x, y - 1) || isActive(x - 1, y - 1);
            if (!used) continue;
            float d = std::max(depth[y * W + x], bgThreshold);
            minD = std::min(minD, d);
            maxD = std::max(maxD, d);
        }
    }
    if (minD > maxD) return mesh;
    float dRange = std::max(1e-5f, maxD - minD);

    std::vector<int32_t> frontIdx(static_cast<size_t>(W * H), -1);
    std::vector<int32_t> backIdx(static_cast<size_t>(W * H), -1);

    float aspect = static_cast<float>(W) / static_cast<float>(H);
    float scaleX = (aspect >= 1.0f) ? 2.0f : 2.0f * aspect;
    float scaleY = (aspect >= 1.0f) ? 2.0f / aspect : 2.0f;
    float zBack = -std::max(0.02f, backThickness);

    auto getFrontVert = [&](int x, int y) -> uint32_t {
        int32_t& id = frontIdx[y * W + x];
        if (id >= 0) return static_cast<uint32_t>(id);
        float nx = (static_cast<float>(x) / static_cast<float>(W - 1) - 0.5f) * scaleX;
        float ny = (0.5f - static_cast<float>(y) / static_cast<float>(H - 1)) * scaleY;
        float dn = std::clamp((depth[y * W + x] - minD) / dRange, 0.0f, 1.0f);
        float nz = dn * depthScale;
        Vec3 col{0.82f, 0.84f, 0.88f};
        if (rgba) {
            size_t off = static_cast<size_t>(y * W + x) * 4;
            col = {rgba[off] / 255.0f, rgba[off + 1] / 255.0f, rgba[off + 2] / 255.0f};
        }
        id = static_cast<int32_t>(mesh.verts.size());
        mesh.verts.push_back({nx, ny, nz});
        mesh.colors.push_back(col);
        return static_cast<uint32_t>(id);
    };

    auto getBackVert = [&](int x, int y) -> uint32_t {
        int32_t& id = backIdx[y * W + x];
        if (id >= 0) return static_cast<uint32_t>(id);
        float nx = (static_cast<float>(x) / static_cast<float>(W - 1) - 0.5f) * scaleX;
        float ny = (0.5f - static_cast<float>(y) / static_cast<float>(H - 1)) * scaleY;
        Vec3 col{0.55f, 0.58f, 0.62f};
        if (rgba) {
            size_t off = static_cast<size_t>(y * W + x) * 4;
            col = {rgba[off] / 255.0f * 0.85f, rgba[off + 1] / 255.0f * 0.85f, rgba[off + 2] / 255.0f * 0.85f};
        }
        id = static_cast<int32_t>(mesh.verts.size());
        mesh.verts.push_back({nx, ny, zBack});
        mesh.colors.push_back(col);
        return static_cast<uint32_t>(id);
    };

    for (int y = 0; y < qH; ++y) {
        for (int x = 0; x < qW; ++x) {
            if (!isActive(x, y)) continue;
            uint32_t f00 = getFrontVert(x, y);
            uint32_t f10 = getFrontVert(x + 1, y);
            uint32_t f11 = getFrontVert(x + 1, y + 1);
            uint32_t f01 = getFrontVert(x, y + 1);

            uint32_t b00 = getBackVert(x, y);
            uint32_t b10 = getBackVert(x + 1, y);
            uint32_t b11 = getBackVert(x + 1, y + 1);
            uint32_t b01 = getBackVert(x, y + 1);

            // Front face (+Z outward, CCW)
            mesh.tris.push_back({f00, f01, f11});
            mesh.tris.push_back({f00, f11, f10});

            // Back face (-Z outward, CW from front)
            mesh.tris.push_back({b00, b11, b01});
            mesh.tris.push_back({b00, b10, b11});

            // Boundary side walls (stitch front edge to back edge)
            if (!isActive(x, y - 1)) {
                mesh.tris.push_back({f00, f10, b10});
                mesh.tris.push_back({f00, b10, b00});
            }
            if (!isActive(x, y + 1)) {
                mesh.tris.push_back({f11, f01, b01});
                mesh.tris.push_back({f11, b01, b11});
            }
            if (!isActive(x - 1, y)) {
                mesh.tris.push_back({f01, f00, b00});
                mesh.tris.push_back({f01, b00, b01});
            }
            if (!isActive(x + 1, y)) {
                mesh.tris.push_back({f10, f11, b11});
                mesh.tris.push_back({f10, b11, b10});
            }
        }
    }

    mesh.recomputeNormals();
    return mesh;
}

MeshAudit auditMesh(const Mesh& m) {
    std::unordered_map<uint64_t, int> ecnt;
    ecnt.reserve(m.tris.size() * 2);
    for (const auto& t : m.tris) {
        ecnt[edgeKey(t[0], t[1])]++;
        ecnt[edgeKey(t[1], t[2])]++;
        ecnt[edgeKey(t[2], t[0])]++;
    }
    MeshAudit a;
    a.verts = m.verts.size();
    a.tris = m.tris.size();
    a.edges = ecnt.size();
    for (const auto& kv : ecnt) {
        if (kv.second == 1) a.boundaryEdges++;
        else if (kv.second > 2) a.nonManifoldEdges++;
    }
    a.eulerChar = static_cast<int>(a.verts) - static_cast<int>(a.edges) + static_cast<int>(a.tris);
    return a;
}

std::vector<uint8_t> buildGLBBytes(const Mesh& m) {
    std::vector<uint8_t> out;
    if (m.verts.empty() || m.tris.empty()) return out;

    std::vector<uint8_t> bin;
    auto appendBytes = [&](const void* data, size_t n) -> size_t {
        size_t off = bin.size();
        bin.resize(off + n);
        std::memcpy(bin.data() + off, data, n);
        while (bin.size() % 4 != 0) bin.push_back(0);
        return off;
    };

    Vec3 vmin{1e9f, 1e9f, 1e9f}, vmax{-1e9f, -1e9f, -1e9f};
    for (const auto& v : m.verts) {
        vmin.x = std::min(vmin.x, v.x); vmin.y = std::min(vmin.y, v.y); vmin.z = std::min(vmin.z, v.z);
        vmax.x = std::max(vmax.x, v.x); vmax.y = std::max(vmax.y, v.y); vmax.z = std::max(vmax.z, v.z);
    }

    size_t posOff = appendBytes(m.verts.data(), m.verts.size() * sizeof(Vec3));
    size_t posLen = m.verts.size() * sizeof(Vec3);
    size_t nrmOff = appendBytes(m.normals.data(), m.normals.size() * sizeof(Vec3));
    size_t nrmLen = m.normals.size() * sizeof(Vec3);
    size_t colOff = appendBytes(m.colors.data(), m.colors.size() * sizeof(Vec3));
    size_t colLen = m.colors.size() * sizeof(Vec3);
    size_t idxOff = appendBytes(m.tris.data(), m.tris.size() * 3 * sizeof(uint32_t));
    size_t idxLen = m.tris.size() * 3 * sizeof(uint32_t);

    char jbuf[2048];
    std::snprintf(
        jbuf, sizeof(jbuf),
        "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Qorcarv C++ WASM MDC\"},"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
        "\"nodes\":[{\"mesh\":0}],"
        "\"materials\":[{\"pbrMetallicRoughness\":{\"metallicFactor\":0.08,\"roughnessFactor\":0.52}}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2},\"indices\":3,\"material\":0}]}],"
        "\"buffers\":[{\"byteLength\":%zu}],"
        "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34963}],"
        "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\",\"min\":[%.5f,%.5f,%.5f],\"max\":[%.5f,%.5f,%.5f]},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\"},"
        "{\"bufferView\":3,\"componentType\":5125,\"count\":%zu,\"type\":\"SCALAR\"}]}",
        bin.size(),
        posOff, posLen, nrmOff, nrmLen, colOff, colLen, idxOff, idxLen,
        m.verts.size(), vmin.x, vmin.y, vmin.z, vmax.x, vmax.y, vmax.z,
        m.normals.size(), m.colors.size(), m.tris.size() * 3
    );

    std::string js(jbuf);
    while (js.size() % 4 != 0) js.push_back(' ');

    uint32_t totalLen = 12 + 8 + static_cast<uint32_t>(js.size()) + 8 + static_cast<uint32_t>(bin.size());
    out.reserve(totalLen);
    auto pushU32 = [&](uint32_t v) {
        uint8_t b[4];
        std::memcpy(b, &v, 4);
        out.insert(out.end(), b, b + 4);
    };
    pushU32(0x46546C67);
    pushU32(2);
    pushU32(totalLen);
    pushU32(static_cast<uint32_t>(js.size()));
    pushU32(0x4E4F534A);
    out.insert(out.end(), js.begin(), js.end());
    pushU32(static_cast<uint32_t>(bin.size()));
    pushU32(0x004E4942);
    out.insert(out.end(), bin.begin(), bin.end());
    return out;
}

static float sdBox(const Vec3& p, const Vec3& b) {
    Vec3 q{std::fabs(p.x) - b.x, std::fabs(p.y) - b.y, std::fabs(p.z) - b.z};
    Vec3 qpos{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)};
    return length(qpos) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
}

static float sdCylY(const Vec3& p, float r, float h) {
    float d_rad = std::sqrt(p.x * p.x + p.z * p.z) - r;
    float d_y = std::fabs(p.y) - h;
    float out = std::sqrt(std::max(d_rad, 0.0f) * std::max(d_rad, 0.0f) + std::max(d_y, 0.0f) * std::max(d_y, 0.0f));
    return out + std::min(std::max(d_rad, d_y), 0.0f);
}

struct EngineState {
    Mesh lastMesh;
    MeshAudit lastAudit;
    std::vector<uint8_t> lastGlb;
    int mvRes = 96;
    float mvBound = 1.3f;
    std::vector<SparseMDCGrid::CameraView> mvViews;

    void finalize(Mesh&& m) {
        lastMesh = std::move(m);
        lastAudit = auditMesh(lastMesh);
        lastGlb = buildGLBBytes(lastMesh);
    }
    void clearAll() {
        lastMesh.clear();
        lastAudit = {};
        lastGlb.clear();
        lastGlb.shrink_to_fit();
        mvViews.clear();
        mvViews.shrink_to_fit();
    }
};

static EngineState g_state;

} // namespace qorcarv

// ==================== WASM / C-API EXPORTS ====================

QORCARV_API void* qorcarv_alloc_bytes(size_t n) {
    return std::malloc(n > 0 ? n : 1);
}

QORCARV_API void qorcarv_free_bytes(void* p) {
    std::free(p);
}

QORCARV_API void qorcarv_clear() {
    qorcarv::g_state.clearAll();
}

// 1-Photo Mode: Depth map (float[W*H], 0..1 closer=larger) + RGBA (uint8[W*H*4]) -> Watertight Solid Mesh + GLB
QORCARV_API int qorcarv_single_view_depth_to_glb(
    int W, int H, const float* depth, const uint8_t* rgba,
    float depthScale, float backThickness, float bgThreshold) {
    qorcarv::Mesh m = qorcarv::buildSingleViewSolid(W, H, depth, rgba, depthScale, backThickness, bgThreshold);
    qorcarv::g_state.finalize(std::move(m));
    return static_cast<int>(qorcarv::g_state.lastMesh.tris.size());
}

// Multi-Photo 360 Mode: Begin -> Add 2..N Views -> Extract Sparse TSDF + Manifold Dual Contouring
QORCARV_API void qorcarv_mv_begin(int res, float bound) {
    qorcarv::g_state.mvRes = std::clamp(res, 24, 192);
    qorcarv::g_state.mvBound = (bound > 0.1f) ? bound : 1.3f;
    qorcarv::g_state.mvViews.clear();
}

QORCARV_API int qorcarv_mv_add_view(
    int W, int H, float fx, float fy, float cx, float cy,
    const float* camPos3, const float* right3, const float* up3, const float* fwd3,
    const float* depth, const uint8_t* rgba) {
    if (W < 2 || H < 2 || !camPos3 || !right3 || !up3 || !fwd3 || !depth) return -1;
    qorcarv::SparseMDCGrid::CameraView vw;
    vw.W = W; vw.H = H; vw.fx = fx; vw.fy = fy; vw.cx = cx; vw.cy = cy;
    vw.camPos = {camPos3[0], camPos3[1], camPos3[2]};
    vw.right = qorcarv::normalize({right3[0], right3[1], right3[2]});
    vw.up = qorcarv::normalize({up3[0], up3[1], up3[2]});
    vw.forward = qorcarv::normalize({fwd3[0], fwd3[1], fwd3[2]});
    vw.depth.assign(depth, depth + static_cast<size_t>(W * H));
    vw.rgb.resize(static_cast<size_t>(W * H));
    for (int i = 0; i < W * H; ++i) {
        if (rgba) {
            vw.rgb[i] = {rgba[i * 4] / 255.0f, rgba[i * 4 + 1] / 255.0f, rgba[i * 4 + 2] / 255.0f};
        } else {
            vw.rgb[i] = {0.82f, 0.84f, 0.88f};
        }
    }
    qorcarv::g_state.mvViews.push_back(std::move(vw));
    return static_cast<int>(qorcarv::g_state.mvViews.size());
}

QORCARV_API int qorcarv_mv_extract_glb() {
    float b = qorcarv::g_state.mvBound;
    qorcarv::SparseMDCGrid grid(qorcarv::g_state.mvRes, {-b, -b, -b}, {b, b, b});
    grid.fuseCameraViews(qorcarv::g_state.mvViews);
    qorcarv::Mesh m = grid.extractManifoldDC(nullptr);
    qorcarv::g_state.finalize(std::move(m));
    return static_cast<int>(qorcarv::g_state.lastMesh.tris.size());
}

// Built-in Sharp Corner + Through-Hole + Thin-Fin MDC Self-Test (callable from JS/WASM)
QORCARV_API int qorcarv_run_sharp_test(int res) {
    int r = std::clamp(res, 24, 160);
    auto sharpObjectSdf = [](const qorcarv::Vec3& p) -> float {
        float base = qorcarv::sdBox(p, {0.65f, 0.55f, 0.65f});
        float hole = qorcarv::sdCylY(p, 0.28f, 0.8f);
        float cutBox = std::max(base, -hole);
        float thinFin = qorcarv::sdBox(p - qorcarv::Vec3(0.82f, 0.12f, 0.0f), {0.32f, 0.30f, 0.035f});
        return std::min(cutBox, thinFin);
    };
    auto sharpColor = [](const qorcarv::Vec3& p) -> qorcarv::Vec3 {
        if (p.x > 0.66f) return {0.92f, 0.45f, 0.22f};
        return {0.72f, 0.80f, 0.90f};
    };
    qorcarv::SparseMDCGrid grid(r, {-1.3f, -1.3f, -1.3f}, {1.3f, 1.3f, 1.3f});
    grid.sampleImplicitSparse(sharpObjectSdf, sharpColor);
    qorcarv::Mesh m = grid.extractManifoldDC(sharpObjectSdf);
    qorcarv::g_state.finalize(std::move(m));
    return static_cast<int>(qorcarv::g_state.lastMesh.tris.size());
}

// Output Buffer & Stats Getters
QORCARV_API const uint8_t* qorcarv_get_glb_ptr() {
    return qorcarv::g_state.lastGlb.empty() ? nullptr : qorcarv::g_state.lastGlb.data();
}
QORCARV_API uint32_t qorcarv_get_glb_size() {
    return static_cast<uint32_t>(qorcarv::g_state.lastGlb.size());
}
QORCARV_API uint32_t qorcarv_get_vert_count() {
    return static_cast<uint32_t>(qorcarv::g_state.lastAudit.verts);
}
QORCARV_API uint32_t qorcarv_get_tri_count() {
    return static_cast<uint32_t>(qorcarv::g_state.lastAudit.tris);
}
QORCARV_API uint32_t qorcarv_get_boundary_edges() {
    return static_cast<uint32_t>(qorcarv::g_state.lastAudit.boundaryEdges);
}
QORCARV_API uint32_t qorcarv_get_nonmanifold_edges() {
    return static_cast<uint32_t>(qorcarv::g_state.lastAudit.nonManifoldEdges);
}
QORCARV_API const float* qorcarv_get_verts_ptr() {
    return qorcarv::g_state.lastMesh.verts.empty() ? nullptr : &qorcarv::g_state.lastMesh.verts[0].x;
}
QORCARV_API const float* qorcarv_get_normals_ptr() {
    return qorcarv::g_state.lastMesh.normals.empty() ? nullptr : &qorcarv::g_state.lastMesh.normals[0].x;
}
QORCARV_API const float* qorcarv_get_colors_ptr() {
    return qorcarv::g_state.lastMesh.colors.empty() ? nullptr : &qorcarv::g_state.lastMesh.colors[0].x;
}
QORCARV_API const uint32_t* qorcarv_get_indices_ptr() {
    return qorcarv::g_state.lastMesh.tris.empty() ? nullptr : &qorcarv::g_state.lastMesh.tris[0][0];
}

#ifndef __EMSCRIPTEN__
int main() {
    // Test 1: C-API Sharp MDC Self-Test
    auto t0 = std::chrono::high_resolution_clock::now();
    int tris1 = qorcarv_run_sharp_test(96);
    auto t1 = std::chrono::high_resolution_clock::now();
    std::printf("[C-API Sharp Test 96^3] tris=%d verts=%u boundary=%u nonManifold=%u glb=%u bytes time=%.2f ms\n",
                tris1, qorcarv_get_vert_count(), qorcarv_get_boundary_edges(),
                qorcarv_get_nonmanifold_edges(), qorcarv_get_glb_size(),
                std::chrono::duration<double, std::milli>(t1 - t0).count());

    // Test 2: C-API 1-Photo Watertight Solid Test (with hole + diagonal pinch stress test)
    int W = 128, H = 128;
    std::vector<float> depth(static_cast<size_t>(W * H), 0.0f);
    std::vector<uint8_t> rgba(static_cast<size_t>(W * H * 4), 255);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = (x - W * 0.5f) / (W * 0.38f);
            float dy = (y - H * 0.5f) / (H * 0.38f);
            float r2 = dx * dx + dy * dy;
            if (r2 < 1.0f && r2 > 0.12f) {
                depth[y * W + x] = 0.25f + 0.75f * std::sqrt(1.0f - r2);
                rgba[(y * W + x) * 4 + 0] = static_cast<uint8_t>(60 + 180 * (x / float(W)));
                rgba[(y * W + x) * 4 + 1] = static_cast<uint8_t>(110 + 120 * (y / float(H)));
                rgba[(y * W + x) * 4 + 2] = 210;
            }
        }
    }
    auto t2 = std::chrono::high_resolution_clock::now();
    int tris2 = qorcarv_single_view_depth_to_glb(W, H, depth.data(), rgba.data(), 0.55f, 0.18f, 0.10f);
    auto t3 = std::chrono::high_resolution_clock::now();
    std::printf("[C-API 1-Photo Solid 128x128] tris=%d verts=%u boundary=%u nonManifold=%u glb=%u bytes time=%.2f ms\n",
                tris2, qorcarv_get_vert_count(), qorcarv_get_boundary_edges(),
                qorcarv_get_nonmanifold_edges(), qorcarv_get_glb_size(),
                std::chrono::duration<double, std::milli>(t3 - t2).count());

    // Test 3: C-API Multi-View 360 TSDF + MDC
    qorcarv_mv_begin(64, 1.3f);
    float dirs[6][3] = {{0,0,1},{0,0,-1},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0}};
    float ups[6][3]  = {{0,1,0},{0,1,0},{0,1,0},{0,1,0},{0,0,-1},{0,0,1}};
    int mW = 64, mH = 64;
    float fov = 70.0f;
    std::vector<float> mvD(static_cast<size_t>(mW * mH));
    std::vector<uint8_t> mvC(static_cast<size_t>(mW * mH * 4), 255);
    for (int vi = 0; vi < 6; ++vi) {
        qorcarv::Vec3 pos{dirs[vi][0] * 2.4f, dirs[vi][1] * 2.4f, dirs[vi][2] * 2.4f};
        qorcarv::Vec3 fwd{-dirs[vi][0], -dirs[vi][1], -dirs[vi][2]};
        qorcarv::Vec3 up0{ups[vi][0], ups[vi][1], ups[vi][2]};
        qorcarv::Vec3 right = qorcarv::normalize(qorcarv::cross(fwd, up0));
        qorcarv::Vec3 up = qorcarv::normalize(qorcarv::cross(right, fwd));
        std::fill(mvD.begin(), mvD.end(), 0.0f);
        for (int py = 0; py < mH; ++py) {
            for (int px = 0; px < mW; ++px) {
                float nx = (px - mW * 0.5f) / fov;
                float ny = -(py - mH * 0.5f) / fov;
                qorcarv::Vec3 rd = qorcarv::normalize(fwd + right * nx + up * ny);
                float t = 0.2f;
                for (int st = 0; st < 48; ++st) {
                    qorcarv::Vec3 p = pos + rd * t;
                    float d = qorcarv::sdBox(p, {0.6f, 0.6f, 0.6f});
                    if (d < 0.003f) { mvD[py * mW + px] = qorcarv::dot(p - pos, fwd); break; }
                    t += d;
                    if (t > 4.5f) break;
                }
            }
        }
        float pArr[3] = {pos.x, pos.y, pos.z};
        float rArr[3] = {right.x, right.y, right.z};
        float uArr[3] = {up.x, up.y, up.z};
        float fArr[3] = {fwd.x, fwd.y, fwd.z};
        qorcarv_mv_add_view(mW, mH, fov, fov, mW * 0.5f, mH * 0.5f, pArr, rArr, uArr, fArr, mvD.data(), mvC.data());
    }
    auto t4 = std::chrono::high_resolution_clock::now();
    int tris3 = qorcarv_mv_extract_glb();
    auto t5 = std::chrono::high_resolution_clock::now();
    std::printf("[C-API Multi-View 64^3] tris=%d verts=%u boundary=%u nonManifold=%u glb=%u bytes time=%.2f ms\n",
                tris3, qorcarv_get_vert_count(), qorcarv_get_boundary_edges(),
                qorcarv_get_nonmanifold_edges(), qorcarv_get_glb_size(),
                std::chrono::duration<double, std::milli>(t5 - t4).count());

    qorcarv_clear();
    return 0;
}
#endif