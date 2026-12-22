from run import *
guard()
def df(name):return pd.read_csv(R/(name+'.csv'))
def fmt(x):
    if isinstance(x,float):
        return f'{x:.4g}' if 0<abs(x)<.001 else f'{x:.6f}'
    return str(x)
def table(frame):
    def line(row):return '| '+' | '.join(map(fmt,row))+' |'
    return '\n'.join([line(frame.columns),line(['---']*len(frame.columns)),*[line(row) for row in frame.itertuples(index=False,name=None)]])
def compare(dom):
    rows=[]
    def pair(label,a,b,p='—'):rows.append([label,a,b,p])
    for case in ev.CASES:
        data=df('scores').query('domain==@dom and case==@case').set_index('model')
        p=df('pairs').query('domain==@dom and case==@case').iloc[0].p
        pair(case,*[f'{r.correct}/{r.n} ({r.accuracy:.3%})' for r in data.itertuples()],p)
        pair(case+' DROP 类别',*[f'{r.exact}/{r.drop} ({r.cat_acc:.3%})' for r in data.itertuples()])
    s=df('summary').query('domain==@dom').iloc[0]
    pair('检测 /60',s.rf_det,s.v2_det)
    pair('IOC 代理 /30',s.rf_ioc,s.v2_ioc)
    pair('两项合计 /90',s.rf_det+s.rf_ioc,s.v2_det+s.v2_ioc)
    for cat,g in df('recall').query("domain==@dom and case=='attack'").groupby('category'):
        pair(cat+' (n='+str(g.n.iloc[0])+')',*[f'{r.recall:.2%} / {r.category_recall:.2%}' for r in g.itertuples()])
    return table(pd.DataFrame(rows,columns=['指标','RF','v2 LightGBM','配对 p']))+f'\n\n检测分 RF − v2 为 {s.difference:+.4f}，95% CI [{s.lo:.4f}, {s.hi:.4f}]。'
for dom in domains:
    for case in ev.CASES:
        assert sha(R/f'final_v2_{dom}'/case/'predictions.csv')==sha(V/f'final_{dom}'/case/'predictions.csv')
t=df('timings').groupby('model').median().drop(columns='trial')
assert len(df('timings'))==6
for model,root in [('rf',R/'E'),('v2',V/'F')]:
    info=loadj(root/'info.json')
    for target in ['Label','attack_cat']:
        t.loc[model,target+'_bytes']=info[target]['size']
        t.loc[model,target+'_train_save']=info[target]['seconds']
    t.loc[model,'train_save']=sum(info[k]['seconds'] for k in ['Label','attack_cat'])
t.to_csv(R/'medians.csv')
checks=loadj('checks.json')
assert len(checks)==6
save('after.json',{p.name:sha(p) for p in S.iterdir()})
assert loadj('before.json')==loadj('after.json')==loadj(V/'frozen.json')
assert not (S/'__pycache__').exists()
model_table=table(pd.DataFrame([[f,(P/f).stat().st_size,sha(P/f)] for f in files],columns=['副本模型','字节','SHA-256']))
report=F/'data/RF_COMPARISON_REPORT.md'
report.write_text(f"""# xh3119 · 随机森林与冻结版 LightGBM 对照

**保留 v2 提交内容。** 课程检测 v2 领先 0.2025/60，raw 领先 0.6518/60。RF 在 raw realistic 每秒多处理约 6,275 包，代价是模型总字节数达到 v2 的 6.34 倍，峰值工作集高约 50.68 MiB。未将代理分或测速换算为门户成绩。

## 1. 实验设计与最终 RF

[预登记协议](../runs/rf/protocol.md) 的 SHA-256 为 {sha(R/'protocol.md')}。训练前写入，结束复核。RF E 两个分类器各 100 棵树，max_depth=16，min_samples_leaf=5，max_features=sqrt，其余使用 sklearn 1.9.1 默认值。训练 n_jobs=4，推理 1，seed 42。二分类达到 0.90 即判攻击，多分类覆盖关闭（2.00 超出概率上限），策略拒绝优先。v2 两阈值均为 0.95。两者均不做推理类别修正。

{model_table}

两域混合训练共 111,632 行，从 tools/v2/train.py 复制权重构造代码。raw 96,632 行，课程 15,000 行乘 5。raw 攻击按类内 sttl、ct_state_ttl、proto 单元适配，与 v2 的 adaptation.json 一致。基础权重两侧各 85,816，多分类另乘上限 8 的逆频率平方根因子。两个任务都传 classifier__sample_weight。复用 v2 的 43 列特征及列转换器，OrdinalEncoder 未见值编码为 -1，数值透传。NaN 小样本拟合、预测通过，未加填补器。RF 按编码数值分裂，LightGBM 显式指定类别列，树的分裂方式有差别。

## 2. 验证选型与全部候选

[实验 CSV](../runs/rf/experiments.csv)。change 依次为树数、深度和叶节点最少样本。efficiency 为两文件总字节，file_sizes 为二分类/多分类字节，train_seconds 为两个 fit 的总秒数。每组 joblib 压缩级别 3，单文件上限 12,000,000 字节。G 多分类超限；E 合计超过 12 MB，两文件分别合规。

{table(df('experiments'))}

每组按 0.50–0.95 间隔 0.05 扫描两阈值，另加关闭覆盖，共 110 对、总计 880 对。仅用 raw_val_balanced 和 k30_val，按正常、攻击的动作正确率 N、A 计算 42N+18A。IOC 在真实与预测标记并集上计分，正确 DENY 得 1，正确 DROP 的类别与影响覆盖各占一半，空并集得 1。正常和攻击层得分 n、a 合为 18.5n+11.5a。各域相加后按 raw 30%、课程 70% 选择。同档差距严格小于 0.2，取合计文件较小者。E 得 79.5772，下一名 C 得 79.3712，差 0.2060。v2 冻结验证目标 79.6582。v2 和 RF 搜索上限相同，实际分别使用 7 和 8 组，v2 曾对训练方案和影响覆盖做额外选择。RF 固定沿用其模板。

## 3. 不依赖动作阈值的验证指标

二分类含 DENY 全部行，PR 为梯形 PR-AUC，AP 为平均精度，Brier 越低越好。多分类仅取真实攻击行，九类概率直接取最大，不使用二分类或强制攻击逻辑，宏平均仅计八种攻击，错判 Normal 计漏报。v2 使用与冻结模型逐字节相同的 F 模型训练时保存的验证概率。下表最后八列为各类 F1。

{table(df('metrics'))}

混淆矩阵行是真实类别，列是预测类别。课程 [RF](../runs/rf/cm_course_rf.csv) 和 [v2](../runs/rf/cm_course_v2.csv)，raw [RF](../runs/rf/cm_raw_rf.csv) 和 [v2](../runs/rf/cm_raw_v2.csv)。

## 4. 冻结后单次基准

测试检测按 normal/attack/realistic 的 15/15/30 加权，IOC 按 5/10/15 加权。类别正确率分母为全部预测 DROP，包含正常误报。各攻击类行取 attack 全集，斜线左侧为阻断召回率（DENY 或 DROP），右侧为真实应 DROP 中实际 DROP 且类别正确的比例。[另含 realistic 各类明细](../runs/rf/recall.csv) · [逐视图 IOC 和检测](../runs/rf/scores.csv)。

### 课程测试

{compare('course')}

### Raw 测试

{compare('raw')}

### 配对推断

{table(df('pairs'))}

rf_only 和 v2_only 是仅该模型动作正确的包数。exact McNemar 对不一致对数用双侧二项检验。unique 按除 packet_id 外的原始行和重复出现序号匹配，合并同域重复视图后各包只算一次。课程共 7,500 条、raw 41,805 条。该检验衡量逐包差异，检测加权分差看 bootstrap 区间。按标签和所属视图组合分层，在层内成对有放回抽样；同一记录对不同视图的加权贡献同时抽取，用等价多项分布抽贡献频次。每域 seed 42，1,000 次，取 2.5% 和 97.5% 分位。区间均低于零；课程 normal 和 realistic 单项未达到 0.05，attack 有差异。各 p 值未作多重校正，结果限于本次分布和固定模型，同源流相关性可能使区间偏窄。没有对 IOC 或效率作显著性检验。

## 5. 效率

[三轮原始数据](../runs/rf/timings.csv)。同机 raw realistic 20,000 行，顺序 RF、v2 交替三轮，各次新进程，相同输出逐字节复核。各指标分别取中位数。时间单位秒，inference 为两分类阶段之和，pps 为 20,000 除以 metadata total。wall 与 process_time 从导入 main 前计到返回，pct 为 CPU/墙钟×100，包含加载及库线程，可能超过 100%。峰值工作集在被测进程用 ctypes GetProcessMemoryInfo 读取。模型训练加保存的时间来自 RF E 与历史 v2 F 的同口径记录，未同期重新训练 v2。

{table(t.T.reset_index())}

RF 单独 fit 为 2.920 和 3.183 秒，v2 历史仅有训练加序列化记录。三轮中位数不能代表评分硬件。RF 加载较慢，多分类推理显著更短。RF 多分类 100 棵树共同输出九类概率，v2 多分类 140×9 棵树。树深、库实现和导入成本也不同，无法从本实验分离各因素的因果贡献。

## 6. 写作素材与解释

- R.2 第 3 问。课程验证 ROC-AUC 为 RF 0.97616、v2 0.97673，macro F1 为 0.62210、0.62664。RF 在 Analysis 上 F1 达 0.3026，v2 为 0.1803；课程测试 attack 中 RF 已 DROP 的类别正确率也略高（77.05% 对 76.46%），但正确分类的 DROP 总数为 1,890 对 1,903。v2 两域检测和 IOC 代理均高。Brier 在课程验证为 0.06641 对 0.06375，说明 v2 概率均方误差较低，不能单独证明校准更优。
- R.3 第 3 问。课程 attack 中 v2 多判对 36 条，raw attack 多判对 546 条。raw Fuzzers 中 v2 阻断 2,035/3,350，RF 1,492/3,350，净差 543 条。RF 在 raw normal 少误报 18 条，仍不足抵消漏报。课程 Fuzzers 的阻断率两者都低于 27%。课程 Worms 只有 7 条，不能外推稳定优势。测试后未重新选型。
- R.4。RF 文件合计 13,566,884 字节，v2 为 2,138,331；加载 0.912 对 0.737 秒，吞吐 13,459 对 7,184 包/秒，CPU 1.656 对 5.844 秒，峰值 269.51 对 218.84 MiB。保留 v2 可获得更小文件、更低峰值和更高检测分，放弃 RF 的吞吐和 CPU 优势。门户效率权重未知，不能据此判断最终总分。

## 7. 技术总结、复核与提交边界

- 控制训练行、权重、预处理、策略和影响模板，使用相同阈值预算，比较分别调优的管线。协议先锁候选和大小淘汰规则，减少事后选择。配对检验利用同包对错，分层 bootstrap 保留测试集构成和共享样本，交替测速减小时间漂移。
- 训练过程中首次启动汇总时 H 尚未完成，待完成后统一计算。k30_val 官方自检 3,079/3,079，0 extra。测试回放首次导入历史工具导致目录断言退出，改为从 RF 副本直接运行原版自检，只将启动 main 的调用指向已生成的输出。未修改提交文件或重新推理。测试自检六项全部 N/N，0 extra，条数如下。

{table(pd.DataFrame(list(checks.items()),columns=['视图','正确条数']))}

- 这是 v2 测试数据第二次用于正式比较，RF 首次、v2 为复现。四次 benchmark 分域各一次，v2 六份 predictions.csv 与历史逐字节相同，另有规定的各三次性能运行。测试结果未用于调参。v2 此前已用过这些数据，历史成绩已知，比较独立性有限。IOC 代理无法衡量参考摘要语义。
- [冻结 RF](../runs/rf/frozen_rf.json)。ST 开始与结束各 12 个文件的 SHA-256 均与 runs/v2/frozen.json 相同，无 __pycache__。副本仅修改二、多分类加载文件名、二分类阈值及 main 配置，保留检查块、签名和文档字符串。所有正式 metadata 的 extra_files 为空。Python 3.12 项目环境，未增加依赖或访问外部服务。RF 未部署，任何替换另由用户决定。
- 全部开发产物不提交。[逐文件清单](../runs/rf/files.txt) 包括 tools/rf/ 的 train、search、select_rf、run、worker、stats_rf、report 脚本，runs/rf/ 的 pipeline_rf 副本、所有模型、验证概率、协议、日志、性能记录与统计表，以及 data/RF_COMPARISON_REPORT.md。本文件仅为开发材料。
""",encoding='utf8')
manifest=R/'files.txt'
paths={manifest,report,*[p for root in (R,F/'tools/rf') for p in root.rglob('*') if p.is_file()]}
manifest.write_text('\n'.join(sorted(p.relative_to(F).as_posix() for p in paths))+'\n')
guard()
print(t.T, len(paths))
