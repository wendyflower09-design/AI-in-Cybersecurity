from run import *
from decimal import Decimal
def tab(key,**kw):return pd.read_csv(R/(key+'.csv'),**kw)
def fmt(x):
    if pd.isna(x):return '—'
    return f'{x:.5f}' if isinstance(x,float) else str(x).replace('|','/')
def table(d):
    def line(row):return '| '+' | '.join(map(fmt,row))+' |'
    return '\n'.join([line(d.columns),line(['---']*len(d.columns)),*[line(row) for row in d.itertuples(index=False,name=None)]])
def compare(dom):
    rows=[]
    for case in ev.CASES:
        group=tab('scores').query('domain==@dom and case==@case').set_index('model').loc[['mc','v2']]
        rows.append([case,*[f'{x.correct}/{x.n} ({x.accuracy:.3%})' for x in group.itertuples()]])
        rows.append([case+' 误报 / 漏报',*[f'{x.fp} / {x.fn}' for x in group.itertuples()]])
        rows.append([case+' DROP 类别',*[f'{x.exact}/{x.drop} ({x.cat_acc:.3%})' for x in group.itertuples()]])
    r=tab('summary').query('domain==@dom').iloc[0]
    rows.extend([['检测 /60',r.mc_det,r.other_det],['IOC 代理 /30',r.mc_ioc,r.other_ioc],['合计 /90',r.mc_det+r.mc_ioc,r.other_det+r.other_ioc]])
    for cat,g in tab('recall').query("domain==@dom and case=='attack'").groupby('category'):
        rows.append([cat+f' (n={g.n.iloc[0]})',*[f'{x.recall:.2%} / {x.category_recall:.2%}' for x in g.set_index('model').loc[['mc','v2']].itertuples()]])
    out=pd.DataFrame(rows,columns=['指标','M','A'])
    out.to_csv(R/f'comparison_{dom}.csv',index=False)
    return table(out)
def audit():
    guard()
    before=tab('before')
    after={str(p):sha(p).upper() for root in (S,F/'runs/rf',F/'runs/lr') for p in root.rglob('*') if p.is_file()}
    assert after==dict(zip(before.Path,before.Hash))
    save('after.json',after)
    matches={}
    for dom in domains:
        for case in ev.CASES:
            for model,root in roots.items():
                out=R/f'final_{model}_{dom}'/case
                meta=loadj(out/'run_metadata.json')
                assert not meta['extra_files'] and {x['file'] for x in meta['model_files']}=={p.name for p in root.glob('*.joblib')}
                if model=='v2':
                    assert sha(out/'predictions.csv')==sha(V/f'final_{dom}'/case/'predictions.csv')
                    matches[dom+'_'+case]=sha(out/'predictions.csv')
    save('predictions_verified.json',matches)
    return len(after)
def build():
    count=audit()
    v=tab('validation')
    d=v[v.M!=v.A]
    disagreement=d.groupby(['domain','A','M','Label']).size().unstack(fill_value=0).reset_index()
    disagreement.columns=['域','A','M','正常','攻击']
    disagreement.to_csv(R/'directions.csv',index=False)
    link=tab('linkage')
    exp=tab('experiments')
    pairs=tab('pairs',dtype={'p':str})
    pairs.p=pairs.p.map(lambda p:format(Decimal(p),'.6g'))
    agg=[]
    for x in tab('summary').itertuples():
        rf=pd.read_csv(F/'runs/rf/summary.csv').query('domain==@x.domain').iloc[0]
        lr=pd.read_csv(F/'runs/lr/summary.csv').query("domain==@x.domain and other=='v2'").iloc[0]
        for model,det,ioc in [('M',x.mc_det,x.mc_ioc),('A',x.other_det,x.other_ioc),('RF',rf.rf_det,rf.rf_ioc),('LR',lr.lr_det,lr.lr_ioc)]:
            agg.append(dict(domain=x.domain,model=model,detection=det,ioc=ioc,total=det+ioc))
    agg=pd.DataFrame(agg)
    agg.to_csv(R/'architectures.csv',index=False)
    t=tab('timings')
    assert t.model.tolist()==['mc','v2']*3
    t=t.groupby('model').median().drop(columns='trial')
    for model,root in roots.items():t.loc[model,'model_bytes']=sum(p.stat().st_size for p in root.glob('*.joblib'))
    t.index=['M','A']
    t.to_csv(R/'medians.csv')
    checks=loadj('checks.json')
    assert len(checks)==6
    report=F/'data/MC_ONLY_COMPARISON_REPORT.md'
    notes=(R/'interpretation.md').read_text(encoding='utf-8-sig')
    report.write_text(f"""# xh3119 · 独立二分类阶段的价值

## 1. 对照与副本

A 为提交目录中的冻结 v2，M 为独立实验副本。两者复用 {MC}，1,926,573 字节，SHA-256 为 {sha(P/MC)}。没有训练或更改权重。顺序仍是 policy → binary → multiclass，策略先拒绝且跳过两个后续阶段。A 以 0.95 为二分类阈值，多分类判攻击且置信度达到 0.95 时可以覆盖二分类放行。

M 仅改 runs/mc_only/pipeline_mc/ 中四个脚本。binaryClassification.py 逐行返回原 ID、0 和 NaN，不调用保留的 load_model。warmUp.py 只加载多分类。multiClassClassification.py 不读取二分类输出，设 ATTACK_THRESHOLD=0.95。当 1−P(Normal) 达到阈值时在八类攻击中取概率最高者，否则选 Normal。置信度为选中类别原概率。main.py 仅更新 STUDENT CONFIG，沿用模板将类别映射为动作，resolve_conflict 直接返回 multiclass_action，同步说明文字。原 docstring 依要求保留，其中旧描述以配置和实际行为为准。其余文件与 v2 逐字节一致；副本不含二分类模型。

## 2. 预登记、评分与选择

[协议](../runs/mc_only/protocol.md) 的 SHA-256 为 {sha(R/'protocol.md')}。仅用 raw_val_balanced 和 k30_val。按标签 0、1 分别计算最终动作准确率 N、A，检测为 42N+18A。IOC 代理按实际或预测标记并集计算，正确 DENY 得 1，正确 DROP 的类别和影响覆盖各占一半，其他 0，空并集为 1。按正常和攻击两层 n、a 合成 18.5n+11.5a。检测加代理取 raw 30% 和课程 70%。正式测试按三个实际视图分别用 15/15/30 与 5/10/15 加权。

{table(exp)}

[原表](../runs/mc_only/experiments.csv) 沿用 RF 字段，binary 和 override 不适用，change 记录多分类规则。M1 直接取九类最大值。M2 最佳阈值 0.95，目标 79.9330，比 M1 的 71.7537 高 8.1793，超出 0.2 同档范围。检测单项最高在 0.85，联合目标在网格上端达到最高。未向外扩展。A 验证目标 79.6582。

## 3. 验证集的反向判断与联动

{table(disagreement)}

{table(link)}

binary_drop 是 A 强制在八类中选取的次数，forced_changes 统计相对九类直接取最大值实际改变的次数。override 表示多分类把二分类放行覆盖为 DROP。A_only、M_only 为两者分歧中仅该方案正确的次数。DENY 完全一致。[按真实类别分解](../runs/mc_only/disagreements.csv) · [逐包记录](../runs/mc_only/validation.csv)

## 4. 最终测试

误报是应 PERMIT 却 DROP，漏报是应 DROP 却 PERMIT。两者策略 DENY 全对。类别正确率分母含全部预测 DROP。每类取 attack 视图，斜线左侧为阻断召回（DENY 或 DROP），右侧为真实应 DROP 中被 DROP 且类别正确的比例。[含 realistic 逐类数据](../runs/mc_only/recall.csv)

### 课程

{compare('course')}

### Raw

{compare('raw')}

### McNemar 与检测分差

{table(pairs)}

{table(tab('summary'))}

mc_only 和 other_only 分别是仅 M 和仅 A 正确的包数。unique 按除 packet_id 外的原始行哈希和出现序号对重复视图去重，双侧精确 McNemar 对不一致对作二项检验。分差为 M−A。按标签和所属视图组合分层，同一包跨视图共同抽样，用多项频数重抽样获得配对加权差，seed 42，1,000 次，取 2.5% 和 97.5% 分位。不同视图的检验未作多重校正，区间不含重新训练和同源流额外相关性。未对 IOC 代理做显著性检验。

### 四方案历史汇总

{table(agg)}

RF、LR 分别引用 [RF 记录](../runs/rf/summary.csv) 和 [LR 记录](../runs/lr/summary.csv)，未重跑。合计不含效率分，代理无法衡量门户对摘要文本的真实评分。

## 5. 效率

{table(t.T.reset_index())}

[原始记录](../runs/mc_only/timings.csv)。raw realistic 共 20,000 行，按 M → A 交替三轮，新进程独立测量，各项分别取中位数。warm_up 到 total 为 metadata 秒数，inference 为两分类耗时和，pps 按 total 折算。wall 自导入 main 前至返回，CPU 用 process_time，pct=100×CPU/wall，可能超过 100%。峰值工作集由进程内 ctypes GetProcessMemoryInfo 获取。模型字节数为磁盘大小，和进程内存含义不同。

{notes}

## 8. 技术、运行与提交边界

- 控制变量为多分类模型、输入、策略、特征处理和 IOC 模板固定。M 的空二分类保留接口与验证成本。预登记限制事后决策，配对统计利用同一包的对错，交替测速降低负载漂移。M 同时改变攻击判定和阶段联动，不能把整体差值都归因于 stage_results。
- [首次验证失败日志](../runs/mc_only/select.log)。最初用 A 的预测类别推断动作，把二分类放行且未达到覆盖阈值的攻击类别也计为 DROP，被断言拦截。改按冻结 A 的实际 final_action 计分，仅实际 DROP 使用预测类别，复核目标与 v2 一致。未修改协议，修正发生于测试前。[修正日志](../runs/mc_only/select_fixed.log)
- 部署时检查函数签名、文档字符串、自测块、main 配置边界和文件散列。M 验证动作、类别、置信度与模拟一致，课程自检 3,180/3,180，raw 6,361/6,361。正式测试仅回放已有输出，执行未修改的官方检查块，跳过重复调用 main。各视图全部 N/N，0 extra。

{table(pd.DataFrame(list(checks.items()),columns=['视图','检查正确条数']))}

- 本次为这些测试数据第四次正式使用。M 第一次，A 仅复现。冻结后各方案每域一次 benchmark，另有规定的计时轮次。A 六份 predictions.csv 与原 v2 逐字节一致，计时预测及 IOC 均与对应基准相同。正式 metadata 无多余文件。没有依据测试调参或更换提交。M 所用多分类模型原本针对两阶段流程选型，可能对 M 略有不利。测试数据已重复使用，单机测量不代表课程环境。
- ST、RF 和 LR 三套管线各 12 个文件的前后散列均符合冻结记录，ST 无 __pycache__。ST 及整个 runs/rf、runs/lr 共 {count} 个文件复核未变。使用项目 Python 3.12 与固定依赖，未调用外部服务或提交推送。
- [开发文件清单](../runs/mc_only/files.txt)。tools/mc_only/ 为校验、选型、部署、运行、监测、统计和报告脚本；runs/mc_only/ 包括 pipeline_mc、模型、协议、散列、日志、预测、自检和统计表。以上与 data/MC_ONLY_COMPARISON_REPORT.md 均不提交。
""",encoding='utf8')
    manifest=R/'files.txt'
    paths={manifest,report,*[p for root in (R,F/'tools/mc_only') for p in root.rglob('*') if p.is_file()]}
    manifest.write_text('\n'.join(sorted(p.relative_to(F).as_posix() for p in paths))+'\n')
    guard()
    print(len(paths),count,t.T)
if __name__=='__main__':build()

