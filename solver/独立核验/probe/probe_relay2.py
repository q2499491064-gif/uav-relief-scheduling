# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
import io, contextlib, time
with contextlib.redirect_stdout(io.StringIO()):
    from probe_relay import *
# 点级覆盖矩阵：候选 x 需求点
allpts = []; owner = []
for j, s in enumerate(SITES):
    for p in need[s]: allpts.append(p); owner.append(j)
allpts = np.array(allpts); owner = np.array(owner)
print("需求点总数", len(allpts))
t0 = time.time()
cands = []; covs = []
for hag in (50, 100, 150, 200, 250, 300):
    C = np.stack([clon, clat, cz + hag], 1)
    bh = avail(C, np.repeat([G01], len(C), 0), L_RG)
    for i in np.where(bh)[0]:
        ok = avail(np.repeat(C[i:i+1], len(allpts), 0), allpts, L_TR)
        if ok.any():
            cands.append((C[i,0], C[i,1], C[i,2], hag)); covs.append(ok)
covs = np.array(covs); cands = np.array(cands)
print("有效候选", len(cands), "用时", round(time.time()-t0), "s")
np.savez('relay_cov.npz', covs=covs, cands=cands, allpts=allpts, owner=owner)
# 单点：覆盖点数最多
k = covs.sum(1).argmax(); print("单站最多覆盖点", covs[k].sum(), "/", len(allpts), cands[k])
# 两站组合：并集覆盖全部需求点？
top = np.argsort(-covs.sum(1))[:1500]
best = (0, None)
for a in range(len(top)):
    u = covs[top[a]] | covs[top[a+1:]]
    cnt = u.sum(1); b = cnt.argmax()
    if cnt[b] > best[0]: best = (cnt[b], (top[a], top[a+1+b]))
print("两站并集最多覆盖点", best[0], "/", len(allpts))
i, j = best[1]
for x in (i, j): print("   站:", cands[x])
un = ~(covs[i] | covs[j])
print("   未覆盖点所属服务区:", {SITES[s]: int((owner[un]==s).sum()) for s in set(owner[un])})
# 三站：贪心补
u = covs[i] | covs[j]
k = (covs & ~u).sum(1).argmax(); print("第三站补覆盖", (covs[k] & ~u).sum(), cands[k]); u |= covs[k]
print("三站后未覆盖:", int((~u).sum()))
