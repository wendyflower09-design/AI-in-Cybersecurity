"""Build tables from the frozen runs without additional inference."""
from run import *
def df(name,**kw):return pd.read_csv(R/(name+'.csv'),**kw)
def fmt(x):
    if isinstance(x,float):
        if np.isnan(x):return '—'
        return f'{x:.6f}'
    return str(x).replace('|','/')
def table(frame):
    def line(row):return '| '+' | '.join(map(fmt,row))+' |'
    return '\n'.join([line(frame.columns),line(['---']*len(frame.columns)),*[line(row) for row in frame.itertuples(index=False,name=None)]])
def compare(dom):
    rows=[]
    for case in ev.CASES:
        data=df('scores').query('domain==@dom and case==@case').set_index('model').loc[list(roots)]
        rows.append([case,*[f'{r.correct}/{r.n} ({r.accuracy:.3%})' for r in data.itertuples()]])
        rows.append([case+' DROP 类别',*[f'{r.exact}/{r.drop} ({r.cat_acc:.3%})' if r.drop else '无 DROP' for r in data.itertuples()]])
    s=df('summary').query('domain==@dom').set_index('other')
    det=[s.lr_det.iloc[0],s.loc['v2','other_det'],s.loc['rf','other_det']]
    ioc=[s.lr_ioc.iloc[0],s.loc['v2','other_ioc'],s.loc['rf','other_ioc']]
    rows.extend([['检测 /60',*det],['IOC 代理 /30',*ioc],['两项合计 /90',*np.add(det,ioc)]])
    for cat,g in df('recall').query("domain==@dom and case=='attack'").groupby('category'):
        rows.append([cat+' (n='+str(g.n.iloc[0])+')',*[f'{r.recall:.2%} / {r.category_recall:.2%}' for r in g.set_index('model').loc[list(roots)].itertuples()]])
    out=pd.DataFrame(rows,columns=['指标','LR','v2 LightGBM','RF'])
    out.to_csv(R/f'comparison_{dom}.csv',index=False)
    return table(out)
def audit():
    guard()
    before=pd.read_csv(R/'before.csv')
    after={str(p):sha(p).upper() for folder in (S,Q) for p in folder.rglob('*') if p.is_file()}
    assert after==dict(zip(before.Path,before.Hash))
    save('after.json',after)
    assert not any((p/'__pycache__').exists() for p in roots.values())
    comparisons={}
    for dom in domains:
        for case in ev.CASES:
            for model,root in roots.items():
                out=R/f'final_{model}_{dom}'/case
                meta=loadj(out/'run_metadata.json')
                assert not meta['extra_files']
                assert {m['file'] for m in meta['model_files']}=={p.name for p in root.glob('*.joblib')}
                if model!='lr':
                    base=V/f'final_{dom}' if model=='v2' else Q/f'final_rf_{dom}'
                    assert sha(out/'predictions.csv')==sha(base/case/'predictions.csv')
                    comparisons[f'{model}_{dom}_{case}']=sha(out/'predictions.csv')
    save('predictions_verified.json',comparisons)
    return len(after)
def efficiency(best):
    runs=df('timings')
    assert len(runs)==9 and list(runs.model)==list(roots)*3
    t=runs.groupby('model').median().drop(columns='trial').loc[list(roots)]
    for model,root in [('lr',R/best),('v2',V/'F'),('rf',Q/'E')]:
        info=loadj(root/'info.json')
        for target in ['Label','attack_cat']:
            t.loc[model,target+'_bytes']=info[target]['size']
            t.loc[model,target+'_train_save']=info[target]['seconds']
        t.loc[model,'train_save']=sum(info[k]['seconds'] for k in ['Label','attack_cat'])
        t.loc[model,'total_bytes']=sum(info[k]['size'] for k in ['Label','attack_cat'])
    t.to_csv(R/'medians.csv')
    return t
def matrices():
    parts=[]
    for dom in domains:
        for model in roots:
            path=(R if model=='lr' else Q)/f'cm_{dom}_{model}.csv'
            cm=pd.read_csv(path,index_col=0)
            parts.append('#### '+dom+' · '+model+'\n\n'+table(cm.rename_axis('真值 / 预测').reset_index()))
    return '\n\n'.join(parts)
def main():
    count=audit()
    experiments=df('experiments')
    q=experiments.query('adopted').iloc[0]
    best=q.id
    t=efficiency(best)
    info=loadj(best+'/info.json')
    params=info['params']
    coeff=df('coefficients')
    coeff.insert(0,'rank',np.arange(1,len(coeff)+1))
    ttl=coeff[coeff.feature.str.contains('ttl')]
    pairs=df('pairs',dtype={'p':str})
    pairs.p=pairs.p.map(lambda p:format(__import__('decimal').Decimal(p),'.5g'))
    statuses=loadj('checks.json')
    assert len(statuses)==6
    models=table(pd.DataFrame([[f,(P/f).stat().st_size,sha(P/f)] for f in files],columns=['LR 文件','字节','SHA-256']))
    text=(R/'validation.log').read_text(encoding='utf8')
    valid=re.search(r'valid entries\s+(\d+) of',text)[1]
    override='关闭（阈值 2.00）' if q.override>1 else f'{q.override:.2f}'
    cm=matrices()
    report=F/'data/LR_COMPARISON_REPORT.md'
    notes=(R/'interpretation.md').read_text(encoding='utf-8-sig')
    report.write_text(f"""# xh3119 · 逻辑回归、LightGBM 与随机森林

## 1. 预登记与最终方案

[协议](../runs/lr/protocol.md) 在训练前写入，SHA-256 为 {sha(R/'protocol.md')}。仅在独立副本中部署 LR，v2 与 RF 的文件均保留。[LR 冻结清单](../runs/lr/frozen_lr.json)

入选 {best} 组，C={params['C']}，log1p={params['log']}。sklearn 1.9.1 LogisticRegression 使用 lbfgs、默认 L2、tol=0.0001、max_iter=2000、random_state=42，多分类使用默认 multinomial。二分类阈值 {q.binary:.2f}，覆盖为 {override}。二分类和多分类迭代次数分别为 {q.iterations}（斜杠分隔），均收敛标志 {q.converged}。没有推理先验修正，策略与 IOC 影响覆盖固定。

{models}

训练复用 v2 F 的 96,632 条 raw 和 15,000 条课程记录，课程权重 ×5。按攻击类别内 sttl、ct_state_ttl、proto 单元适配，基础正负总权重各 85,816，多分类额外乘封顶 8 的逆频率平方根修正，用 classifier__sample_weight 传入。适配诊断与 v2 相同，验证标签表与 RF 一致。

模型文件包含整个 Pipeline。features.build_features 输出 43 列。proto、state、service 用稠密 OneHotEncoder，min_frequency=20，未知值优先映射至稀有组。两块数值列均用中位数补空、增加缺失指示、StandardScaler 标准化。开启 log1p 的组在补空后先截断负值到 0，再调用 numpy.log1p，适用字段为 {PROTOCOL[4]}。均是可导入函数，无需上传额外模块。端口保留数值和缺失标记，线性项不能自然表达相邻端口具有完全不同的服务含义。

## 2. 八组实验

[原始台账](../runs/lr/experiments.csv)。change 为 C/log1p，override=2 表示关闭。efficiency 为压缩后总字节，file_sizes 和 iterations 按二分类/多分类排列。train_seconds 为两个 fit 合计，converged 表示两者均未出现 ConvergenceWarning；逐模型诊断保存在各候选的 info.json。joblib 压缩级别 3，单文件上限 12,000,000 字节。

{table(experiments)}

raw_val_balanced 与 k30_val 分别 13,804、7,500 行。每组扫描两个阈值 0.50 至 0.95、步长 0.05，覆盖另加关闭，共 880 对。N、A 表示 Label 0、1 的动作准确率，检测 42N+18A。IOC 真实或预测被标记的并集为分母，正确 DENY 计 1，正确 DROP 的类别、影响覆盖各计一半，空并集为 1。按两层得分 n、a 计算 18.5n+11.5a。目标为两项相加后 raw 30%、课程 70%。每组取首次最高分，距合规最佳严格小于 0.2 时选总字节最小者。三者搜索上限相同，v2 曾额外比较数据方案、类别修正和影响覆盖。

## 3. 验证集与系数

二分类用验证全体，PR 为梯形 PR-AUC，另列 AP，Brier 越小越好。多分类只在真实攻击行上直接取九类最大概率，错判 Normal 计漏报。macro 为八攻击类 F1 均值。复用 RF 实验的两组基线指标，六张混淆矩阵见附录。

{table(df('metrics'))}

### 二分类系数绝对值前 15

{table(coeff.head(15))}

### 全部 TTL 相关项

{table(ttl)}

[完整系数](../runs/lr/coefficients.csv)。正号提高预测攻击对数几率，负号降低。数值项以变换后的一个标准差为单位，类别指示项仍为 0/1。系数受正则化、共线性与编码影响，不能作为因果排序。

## 4. 测试与配对统计

实际三个视图的检测权重为 15/15/30，IOC 为 5/10/15。DROP 类别准确率含正常误报。每一攻击类别取 attack 全集，斜线左侧为最终 DENY 或 DROP 的召回率，右侧为应 DROP 中实际 DROP 且类别正确的比例。[包含 realistic 逐类结果](../runs/lr/recall.csv)

### 课程

{compare('course')}

### Raw

{compare('raw')}

### 检测分差与 95% 置信区间

{table(df('summary'))}

### 双侧精确 McNemar 检验

{table(pairs)}

other 是对手，lr_only 和 other_only 为仅对应模型动作正确的数量。逐视图比较同一包，unique 对共享记录按除 packet_id 外的行哈希及出现序号合并，避免重复计数。对不一致对做双侧二项检验。检测分差为 LR 减对手。按标签与视图成员关系分层，将同一条记录在多个视图的加权贡献联动，用多项分布抽取差值频数，seed 42，1,000 次，取 2.5% 和 97.5% 分位。p 值未经多重校正，区间未覆盖重新训练与同源流相关性。未检验 IOC 或效率显著性。

## 5. 效率

[逐轮记录](../runs/lr/timings.csv)。raw realistic 每次 20,000 包，新进程按 LR、v2、RF 顺序循环三轮，各项独立取中位数。inference 为两分类阶段之和，pps 用 metadata total 换算，wall 从导入 main 前到返回，CPU 为 process_time，pct=100×CPU/wall，包含依赖库线程，可能超过 100%。ctypes GetProcessMemoryInfo 在工作进程内读取峰值工作集。时间单位秒。train_save 为训练及保存，基线用历史同口径记录，未同时重训。

{table(t.T.reset_index())}

{notes}

## 8. 技术与合规核验

- 在相同输入、训练样本及权重下，为线性模型单独配置编码、缩放与可选对数变换。只比较各自选好阈值的完整流水线，差异不能全归于分类算法。预登记、收敛检查和冻结用于限制事后选型。配对检验、共享抽样和交替计时分别控制样本差异、重复视图和机器负载漂移。
- 这是该测试数据第三次正式使用。LR 首次，v2 和 RF 仅复现。每个模型每域一次 benchmark，另有指定的交替效率运行。两基线共 12 份 predictions.csv 与历史逐字节相同，9 次效率运行的预测及 IOC 也与对应基准一致。测试后未调参，未替换提交。IOC 是代理，测试分布与本机硬件不代表评分环境。
- k30_val 官方自检 {valid}/{valid}，0 extra。测试回放用副本中原版检查块读取已完成输出，仅跳过重复调用 main。以下六项每个检查均 N/N，0 extra。所有正式 metadata 无额外文件。

{table(pd.DataFrame(list(statuses.items()),columns=['视图','正确条数']))}

- ST 和 RF 副本各 12 个文件的前后散列与冻结记录相同。另对 ST 加整个 runs/rf 合计 {count} 个文件复核，无增删或内容变化。ST 无 __pycache__。副本保留原模块签名、自检和文档字符串，main 只改 STUDENT CONFIG。使用项目 Python 3.12，未增加依赖或访问外部服务。
- [逐文件清单](../runs/lr/files.txt)。tools/lr/ 下训练、评分、部署、基准、进程监测、统计与报告材料，runs/lr/ 下模型、pipeline_lr、日志、数据表、协议、复现和自检结果，以及 data/LR_COMPARISON_REPORT.md 均只供开发，全部不提交。

## 附录 · 验证攻击行混淆矩阵

{cm}
""",encoding='utf8')
    manifest=R/'files.txt'
    paths={manifest,report,*[p for root in (R,F/'tools/lr') for p in root.rglob('*') if p.is_file()]}
    manifest.write_text('\n'.join(sorted(p.relative_to(F).as_posix() for p in paths))+'\n')
    guard()
    print(t.T,len(paths))
if __name__=='__main__':main()

