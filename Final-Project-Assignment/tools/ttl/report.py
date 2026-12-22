from train import *
import re
guard()
def csv(n):return pd.read_csv(R/(n+'.csv'))
def table(d):
    def fmt(v):
        if pd.isna(v):return '—'
        if isinstance(v,float):return f'{v:.5f}'.rstrip('0').rstrip('.')
        return str(v)
    return '\n'.join('|'+'|'.join(map(fmt,row))+'|' for row in [d.columns,['---']*len(d.columns),*d.itertuples(index=False,name=None)])
h=csv('before')
h['after']=[sha(S/n) for n in h.file]
h['match']=h.before==h.after
assert h.match.all() and len(h)==11
h.to_csv(R/'st_hash_comparison.csv',index=False)
assert not (S/'__pycache__').exists()
lock=load('locked.json')
assert lock['grid']==sha(R/'grid_val.csv') and lock['protocol']==sha(R/'protocol.md')
for v,r in lock['models'].items():
    root=R/('pipe_'+v)
    for p in S.glob('*.py'):
        expected=p.read_bytes()
        if p.name=='multiClassClassification.py':expected=expected.replace(b'ATTACK_THRESHOLD = 0.95',f"ATTACK_THRESHOLD = {r['threshold']}".encode())
        assert expected==(root/p.name).read_bytes()
    assert sha(root/M)==r['sha256']
for n,info in load('training.json').items():
    f=modelpath(n)
    assert sha(f)==info['sha256'] and f.stat().st_size<12000000 and re.fullmatch(r'xh3119_multiClassClassification_[A-Za-z0-9-]+\.joblib',f.name)
metas=list(R.rglob('run_metadata.json'))
assert len(metas)==18 and all(not load(f)['extra_files'] and [r['file'] for r in load(f)['model_files']]==[M] for f in metas)
g=csv('grid_val')
cols='name threshold raw_det raw_ioc course_det course_ioc objective delta model_bytes seconds'.split()
best=g.loc[g.groupby('name').objective.idxmax(),cols]
assert len(g)==73 and not best.threshold.isin([.8,.99]).any()
tests=[];checks=[]
for v,ds in load('finalists_test.json').items():
    for d,z in ds.items():
        tests.append(dict(model=v,domain=d,detection=z['detection'],IOC=z['ioc'],**{k:r['accuracy'] for k,r in z['cases'].items()}))
        for k,r in z['cases'].items():
            checks.append(dict(model=v,domain=d,case=k,packets=r['packets'],entries=r['official'],category_mismatch=r['category_mismatch'],extra=0))
assert len(checks)==12 and sum(r['category_mismatch'] for r in checks)==0
e=csv('efficiency_medians')
a,b=[e.set_index('rule').loc[n] for n in ('T0','T2')]
imp=csv('importance')
assert len(imp)==43
sl=csv('ttl_slices')
pc=csv('per_class')
assert not any(load('repro.json').values())
s=f"""# TTL 特征消融实验 · xh3119

**维持当前 M2，未切换。** 按验证集选出的 Tbest 是 T2（200 轮、31 叶、阈值 0.97），主目标 80.02887，比 T0 高 0.09590，达到 79.73297 的分数线。部署条件未满足。ST 的 multiClassClassification.py 固定使用 0.95，同一模型在该阈值仅得 79.66697，落后 0.26600。T1 最优版本可直接加载，得分 79.85906。协议仅考察总冠军的部署资格，没有顺延或按测试结果重新选择。

## 协议与复现

以下相对路径均从 FP/runs/ttl 起算。protocol.md 的 SHA-256 为 `{lock['protocol']}`，训练前写入 protocol.sha256，结束复核通过。locked.json 在正式测试前锁定模型、阈值与 grid_val.csv 哈希。种子 42，项目 .venv，禁写字节码，UTF-8，无新依赖。

- 按 tools/v2/split.py 的字符串读取顺序合并 raw_train_balanced 96,632 行和 k30_fit 15,000 行。验证 raw_val_balanced 13,804 行、k30_val 7,500 行，沿用原划分。tools/ttl/train.py 从 tools/v2/train.py 复制 F 训练逻辑，从 tools/build_domain_training.py、tools/train_domain_models.py 复制其调用的权重和 Pipeline 函数。
- raw 各攻击类按 (sttl, ct_state_ttl, proto) 分层，课程同类至少 8 条的组单列，余项合并。权重为 0.35 + 0.65 × 课程占比 / raw 占比，截到 [0.35,4] 后类内均值归一，adaptation.json 与 v2 相等。课程初始权重 5。平衡两种 Label 的权重总和，再乘 sqrt(N/(9×类别数目))，上限 8，其中类别数目指该类样本数。所有模型共用这组权重。T1 仍间接使用 TTL 进行样本加权。
- T0 复用冻结模型，SHA-256 为 `{sha(S/M)}`。T0r 与其文件长度分别为 1,926,574 和 1,926,573 字节，序列化哈希不同。21,304 × 9 个概率逐值相等，最大绝对差 0，在 0.95 下类别和动作差异均为 0，见 repro.json。基准仍为 T0。
- 单域检测 42N + 18A，IOC 代理 18.5n + 11.5a。按正常、攻击分别计算，检测比较最终动作和真实 verdict。IOC 分母取真实与预测标记的并集，正确 DENY 得 1，正确 DROP 的类别命中和冻结 impact 覆盖各占一半。主目标为 0.3 raw + 0.7 course 的检测与代理分之和。门户实际 IOC 分数未知。

## 验证结果

每行一个配置的最佳阈值。名称后两数为轮数和叶数。T0/T0r 都为 140/31。深度 7，学习率 0.09，最小叶样本 30，训练 4 线程，推理 1 线程。seconds 仅计 fit，T0 未训练。F 已包含在每个变体四组参数内。T0 固定 0.95，其余各试 0.80、0.85、0.90、0.93、0.95、0.97、0.98、0.99，共 73 行。没有端点胜出，未扩展 0.995。完整精度见 grid_val.csv。

{table(best)}

### 同参数对照与跨域差距

- 固定 F 与 0.95。T0 79.93297，T2 79.71533（−0.21764），T1 79.39602（−0.53695）。在去掉原始 TTL 后，再去掉计数下降 0.31931。单独重调 F 的阈值至 0.97，T2 得 80.01159，T1 得 79.70121。调参结果同时受到模型容量和阈值影响。
- T0 的 raw / course 合计 82.18421 / 78.96815，相差 3.21605。T1 为 82.59431 / 78.68680，差距增至 3.90750。检测差距从 2.36070 扩至 2.63270。两域结果未显示去除三列能缩小差距。

## R.2 诊断

T0 共 43 个特征。三列累计贡献 {imp[imp.ttl].share_pct.sum():.3f}% 的分裂增益。sttl 第 3，dttl 第 14，ct_state_ttl 第 23。gain 反映树训练时采用这些列的程度，相关特征可能互相替代，不能把占比直接解释为准确率损失。

{table(imp[['rank','feature','gain','share_pct','ttl']])}

### 按源 TTL 切片

以下 T1 一律指 200/47、0.95。误报率为正常包中 DROP 的比例，漏报率为攻击包中 PERMIT 的比例。DENY 按策略正确计，分母为零显示横线。所有率均为 0–1 小数。sttl=31 的 9,084 条全是正常包，两模型均零误报。254 组有 8,263 条攻击，T1 少漏 192 条、多误报 10 条。该组 T0 在 raw 的 113 条正常包上误报率达 27.43%，课程为 2.76%，组内分布也存在差异。

{table(sl[['domain','sttl','normal','attack','T0_fpr','T1_fpr','T0_fnr','T1_fnr']])}

### 类别与动作

排除策略 DENY，在所有其余包上计算各攻击类的一对其余类指标，PERMIT 视作 Normal，变化为 T1 减 T0。Worms 召回从 15/21 降至 11/21，F1 降 12.14 个百分点，样本极少。Analysis、Backdoor 召回各降 4.96、3.42 个百分点。Fuzzers 召回升 6.34 个百分点。不能仅凭这组调优后对照归因于 TTL。

{table(pc)}

{table(csv('disagreement'))}

481 条动作改变中，35 条正常（7.28%），446 条攻击（92.72%）。T1 净增加 9 个误报、减少 184 个漏报。类别正确率及 impact 覆盖也影响主目标。


## 正式测试与效率

只对 T0 与 T2 各用原 benchmark.py 回放两个域一次。课程 normal 和 attack 合计覆盖 k30_test.csv 的 7,500 行，realistic 为同一测试池的 90/10 视图，沿用 tools/v2/partition.py 的 testsets 文件。测试按实际三组准确率加权 15/15/30，IOC 按 5/10/15 加权。T0 六组 predictions.csv 和 ioc_report.json 均与冻结 M2 回放逐字节相等。T2 检测分在课程和 raw 分别减少 0.37711 和 0.53343，代理分分别减少 0.17973 和 0.44349。结果仅作记录，没有用于重新选择。

{table(pd.DataFrame(tests))}

官方 generateIOCReport.py 的 __main__ 通过 runpy 执行。worker.py 在检查进程中跳过已完成的 main.main 调用，直接核验原输出，避免再推理。12 组各六项均 N/N，额外条目为零。另逐条核对 DROP 的 category 与预测类别。格式通过不代表类别与真值相符。

{table(pd.DataFrame(checks))}

两个独立副本交替启动新进程，在 20,000 条 raw realistic 上各做三次额外计时，逐列取中位数。各次预测和 IOC 对应正式回放逐字节一致。total 为 run_metadata 总秒数（含 warm_up），pps 为包数除以 total。wall 含导入，cpu 为进程 CPU 秒，pct 为 100 × cpu / wall，允许多核超过 100%。Windows GetProcessMemoryInfo 峰值工作集含加载阶段，单位 MiB。

{table(e)}

## 可改写的报告材料

- R.1 第 1、2 问。策略先执行，DENY 跳过分类。multiclass 在八类中选最高攻击类或输出 Normal，binary 按 packet_id 读取 stage_results 中的类别。两者同源，无需第二个模型。T0 的 binary 中位耗时 0.006 秒。
- R.2 第 1、2 问。用 LightGBM gain 定位可能的捷径，再以同参数删列、按源 TTL 分层、每类指标和跨域分差交叉检查。T0/T1/T2 输入 43/40/41 列。sttl 占 8.63% gain，31 组只有正常包，说明采集环境与标签高度相关。全删后同参数损失 0.53695 分，重调后仅损失 0.07391 分，但跨域差距扩大 0.69145 分。
- R.2 第 3 问。T2 保留派生计数，验证提高 0.09590 分。收益依赖 0.97 阈值，直接换文件无法复现。T1 无三列特征仍有训练权重依赖。保留现有 M2，不能把本结果推广到新采集网络。
- R.3 冲突和数据。binary 与多分类动作相同，冲突函数沿用 binary。仅用两个验证集选择参数，协议先锁定，之后冻结两名入围者。测试检测课程 55.35734 对 54.98023，raw 57.80194 对 57.26851，顺序均为 T0、T2。
- R.4 准确与效率。T2 从 140 增至 200 轮，模型多 {int(b.model_bytes-a.model_bytes):,} 字节，峰值工作集增加 {b.MiB-a.MiB:.2f} MiB，总耗时增加 {b.total-a.total:.3f} 秒（{100*(b.total/a.total-1):.1f}%），吞吐下降 {100*(1-b.pps/a.pps):.1f}%。树数随调参改变，不能将耗时差全部归因于删除两列。

## 技术、部署与合规

- T1 用 FunctionTransformer 序列化 include_ttl=False。T2 在 tools/ttl/train.py 的 partial_ttl 中先建特征再丢两列，ColumnTransformer 显式选择余下列。导出前改回 ST 已有的 features.build_features，保留拟合后的列选择器。四个 T2 模型导出再加载均与本地封装在验证集上概率逐值一致，无需部署本地封装。OrdinalEncoder 未知值为 −1。
- T2 模型文件能加载，但阈值由模板控制。只有实验副本 pipe_T2/multiClassClassification.py 的 ATTACK_THRESHOLD 从 0.95 变成 0.97。main.py 全文未变，因此 T2 运行元数据的静态 conflict_rule 仍描述原 M2 的 0.95 和旧成绩，实际阈值以副本代码与 locked.json 为准。若未来允许改阈值，需同时更新说明、替换同名模型、重新冻结、检查等价性并在全新环境复现。本次未实施任何提交切换。
- ST 实验前后 11/11 文件 SHA-256 与 frozen_m2.json 相同，见 st_hash_comparison.csv。ST 无额外文件及 __pycache__。main.py 第 46–71 行 STUDENT CONFIG 及其外部均未改。两个实验副本逐字节核对除上述阈值外的所有 Python 内容，benchmark、__main__、docstring、签名均未改。18 份 run_metadata 的 extra_files 全空，均仅列出 {M}。全部 10 个模型均符合 xh3119_任务_名称.joblib 规则，最大 {g.model_bytes.max():,} 字节，小于 12,000,000。
- v2 测试集按此前冲突实验的第六次累计，本次为第七次正式使用，历史成绩已知。重复使用限制独立性。评分与两个域均源自 UNSW-NB15，环境痕迹可能延续。未验证新网络，T2 保留 ct_state_ttl，三方案权重仍含 TTL 分组。搜索仅四组树参数与离散阈值，单种子，未检验小分差的统计显著性。T0r 仅证明本环境验证预测可复现。

## 仅供开发，不提交

- tools/ttl/ 下 train.py 训练与导出，select_ttl.py 验证选型，diagnose.py 诊断，final.py 正式回放与计时，worker.py 复用 runs/conflict/worker.py 检查和测资源，report.py 核验与生成报告。
- runs/ttl/ 全目录含协议和哈希、模型及验证概率、预选记录、诊断表、pipe_* 副本、final_* 与 time_* 输出、日志和完成标记、哈希清单、报告与 files.txt。所有模型留在实验目录。
- data/TTL_ABLATION_REPORT.md 为报告副本。上述文件均不加入 ST。
"""
name='TTL_ABLATION_REPORT.md'
(R/name).write_text(s,encoding='utf8')
shutil.copyfile(R/name,F/'data'/name)
assert sha(R/name)==sha(F/'data'/name)
manifest=R/'files.txt'
manifest.touch()
manifest.write_text('\n'.join(sorted(str(p.relative_to(F)) for d in (R,F/'tools/ttl') for p in d.rglob('*') if p.is_file()))+'\ndata/'+name+'\n',encoding='utf8')
print('verified',sha(R/name),len(h),len(metas))
