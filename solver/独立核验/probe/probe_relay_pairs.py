# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
import numpy as np, time, math
d = np.load('relay_cov_fine.npz'); covs, cands, allpts, owner = d['covs'], d['cands'], d['allpts'], d['owner']
SITES = [f"S{i:03d}" for i in range(1,16)]
n, m = covs.shape
pc = covs.sum(0)
order_pts = np.argsort(pc)
print("候选", n, "需求点", m, "；最难覆盖的 8 个点（被多少候选覆盖）:", [(SITES[owner[j]], int(pc[j])) for j in order_pts[:8]])
P = np.packbits(covs, axis=1); POP = np.array([bin(i).count('1') for i in range(256)], np.uint16)
t0 = time.time()
# 两站精确搜索：站对中至少一个站覆盖最难点 p1
p1 = order_pts[0]
A1 = np.where(covs[:, p1])[0]
best = (0, None); full = []
for a in A1:
    u = POP[P[a] | P].sum(1)
    b = int(u.argmax())
    if u[b] > best[0]: best = (int(u[b]), (a, b))
    if u[b] == m: full += [(a, bb) for bb in np.where(u == m)[0]]
print(f"两站精确搜索（|A1|={len(A1)}，用时 {time.time()-t0:.0f}s）：最多覆盖 {best[0]}/{m}；全覆盖站对数 {len(full)}")
a, b = best[1]; un = ~(covs[a] | covs[b])
print("  最佳站对:", np.round(cands[a], 4), np.round(cands[b], 4))
print("  未覆盖:", {SITES[s]: int((owner[un] == s).sum()) for s in set(owner[un])})
# 三站：对最好的若干站对，找第三站补齐
t0 = time.time()
best3 = None
cand_pairs = []
for a in A1[:600]:
    u = POP[P[a] | P].sum(1)
    for b in np.argsort(-u)[:3]: cand_pairs.append((int(u[b]), a, b))
cand_pairs.sort(reverse=True)
seen = set(); found = []
for _, a, b in cand_pairs[:400]:
    key = tuple(sorted((a, b)))
    if key in seen: continue
    seen.add(key)
    uab = P[a] | P[b]
    u = POP[uab | P].sum(1)
    c = int(u.argmax())
    if u[c] == m: found.append((a, b, c))
    if len(found) >= 5: break
print(f"三站全覆盖组合（抽样搜索，用时 {time.time()-t0:.0f}s）: {len(found)} 个")
lo0, la0 = 109.2308517, 23.0085095
def km(i):
    return math.hypot((cands[i,0]-lo0)*102.5, (cands[i,1]-la0)*110.8)
for f in found[:5]:
    print("  ", "  ".join(f"({cands[i,0]:.4f},{cands[i,1]:.4f},海拔{cands[i,2]:.0f},离地{cands[i,3]:.0f},{km(i):.1f}km)" for i in f))
# 每个服务区：能完整覆盖它的候选数
fullsite = [int(covs[:, owner == j].all(1).sum()) if (owner == j).any() else -1 for j in range(15)]
print("能完整覆盖各服务区的候选数:", dict(zip(SITES, fullsite)))
