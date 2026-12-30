# 本程序及代码是在人工智能工具辅助下完成的
# AI工具：Claude Code，模型版本：Claude Opus 5.5，开发机构：Anthropic，发布日期：2026-09-22
# 说明：AI辅助搭建代码框架，模型逻辑、参数设置、结果验证由参赛团队独立完成。
import numpy as np
d = np.load('relay_cov.npz'); covs, cands, allpts, owner = d['covs'], d['cands'], d['allpts'], d['owner']
SITES = [f"S{i:03d}" for i in range(1,16)]
print("候选", len(cands), "需求点", len(allpts))
k = covs.sum(1).argmax(); print("单站最多覆盖点", covs[k].sum(), cands[k], "未覆盖:", {SITES[s]: int(((owner==s)&~covs[k]).sum()) for s in range(15) if ((owner==s)&~covs[k]).sum()})
top = np.argsort(-covs.sum(1))[:3000]
best = (0, None)
for a in range(len(top)-1):
    u = covs[top[a]] | covs[top[a+1:]]
    cnt = u.sum(1); b = cnt.argmax()
    if cnt[b] > best[0]: best = (cnt[b], (top[a], top[a+1+b]))
    if best[0] == len(allpts): break
print("两站并集最多覆盖点", best[0], "/", len(allpts))
i, j = best[1]
for x in (i, j): print("   站:", np.round(cands[x], 4), "覆盖", covs[x].sum())
un = ~(covs[i] | covs[j])
print("   未覆盖点所属服务区:", {SITES[s]: int((owner[un]==s).sum()) for s in set(owner[un])})
# 所有能单独 + 两站完全覆盖的组合数量
full_pairs = 0
if best[0] == len(allpts):
    for a in range(len(top)-1):
        u = covs[top[a]] | covs[top[a+1:]]
        full_pairs += int((u.sum(1) == len(allpts)).sum())
    print("   两站全覆盖组合数(前3000候选内):", full_pairs)
