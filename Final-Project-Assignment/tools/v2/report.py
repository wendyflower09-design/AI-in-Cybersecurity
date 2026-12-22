from deploy import *
def table(frame):
    def fmt(v):
        return (f'{v:.4f}' if isinstance(v,float) else str(v)).replace('|','/')
    def line(row):return '| '+' | '.join(map(fmt,row))+' |'
    return '\n'.join([line(frame.columns),line(['---']*len(frame.columns)),*[line(row) for row in frame.itertuples(index=False,name=None)]])
def tab(name):return pd.read_csv(R/(name+'.csv'))
assert hashes()==loadj('frozen.json')
assert not (R/'fresh_venv').exists() and not (S/'__pycache__').exists()
assert all(v['equal'] for v in loadj('fresh_compare.json').values())
sel=loadj('selection.json')
q=sel['result']
cfg=(S/'main.py').read_text().split('# ============================== STUDENT CONFIG')[1].split('# ============================ END STUDENT CONFIG')[0].split('\n',1)[1]
changes=['raw 单域','混合 ×5','混合 ×5 去 TTL','混合 ×3','混合 ×7','混合 ×5 紧凑','混合 ×5 加深']
reasons=['课程检测仅 49.25','最高分，F 差距小于 0.2','较 B 低 0.289','同档大于 F','较 B 低 0.225','同档最小','同档最大']
rows=[]
def exp(i,change,s,eff,yes,why):
    rows.append(dict(id=i,change=change,**{k:s[k] for k in ['binary','override','raw_det','raw_ioc','course_det','course_ioc','det','ioc','objective']},efficiency=eff,adopted=yes,reason=why))
for j,r in tab('training').iterrows():
    p=loadj(r.id+'/info.json')['params']
    exp(r.id,changes[j]+' '+ '/'.join(str(p[k]) for k in ['n_estimators','num_leaves','max_depth','learning_rate']),r,str(r.bytes)+' B',r.id=='F',reasons[j])
exp('H','两折类别修正与重扫',sel['weighted'],'2138331 B',False,'第二个留出结果下降')
exp('I','混淆覆盖与阈值重扫',q,'2138331 B',True,'覆盖至少两成的混淆')
threads=tab('threads').groupby('threads').median().reset_index()
for t in threads.itertuples():
    exp('T'+str(t.threads),'推理线程 '+str(t.threads),q,f'{t.pps:.0f} pps / {t.cpu:.4f}s / {t.pct:.1f}%',t.threads==1,'CPU 最少' if t.threads==1 else '更快，CPU 时间较长')
experiments=pd.DataFrame(rows)
experiments.to_csv(R/'experiments.csv',index=False)
counts=tab('counts').rename(columns={'Unnamed: 0':'dataset'})
n=loadj('counts.json')
old=[]
for name in ['normal','attack','realistic','normal_small','attack_small','realistic_small']:
    val=n['loose_'+name]['total'];total=n['old_'+name]['total']
    old.append([name,total,0,val,f'{val/total:.3%}'])
results=[];timings=[];errors=[];overrides=[]
for domain in ['course','raw']:
    res=loadj(domain+'.json')
    for case,r in res['rows'].items():
        out=R/('final_'+domain)/case
        ok=r['drop_category_correct'];drops=r['drop']
        results.append([domain,case,f"{r['correct']}/{r['packets']}",f"{r['accuracy']:.3%}",r['ioc'],f'{ok}/{drops} ({ok/drops:.2%})',str(r['checked'])+'/'+str(r['checked']),'/'.join(str(int(i)) for i in r['lengths'])])
        cm=pd.read_csv(out/'actions.csv',index_col=0).reindex(index=['DENY','DROP','PERMIT'],columns=['DENY','DROP','PERMIT'],fill_value=0)
        errors.append([domain,case,*cm.to_numpy().flatten()])
        timings.append(dict(domain=domain,case=case,**r['times'],pps=round(r['packets']/r['times']['total'])))
        pred=pd.read_csv(out/'predictions.csv')
        overrides.append([domain,case,int((pred.policy_decision=='DENY').sum()),int((pred.binary_pred==1).sum()),int(((pred.binary_pred==0)&(pred.final_action=='DROP')).sum()),int(((pred.attack_cat_pred=='Normal')&(pred.final_action=='DROP')).sum())])
def matrix(rows,names):return table(pd.DataFrame(rows,columns=names.split()))
def grid():
    g=tab('final_grid')
    return table(g[((g.binary==.95)&g.override.isin([.5,.9,.95,2]))|((g.binary==.5)&(g.override==.5))])
models=table(pd.DataFrame([[f,(S/f).stat().st_size,sha(S/f)] for f in files],columns=['模型','字节','SHA-256']))
report=F/'data/V2_REPORT.md'
manifest=R/'files.txt'
paths=[p for root in (D,R,F/'tools/v2') for p in root.rglob('*') if p.is_file()]
paths.extend([report,manifest,*[S/p.name for p in (R/'backup_v1').iterdir()]])
manifest.write_text('\n'.join(sorted({p.relative_to(F).as_posix() for p in paths}))+'\n')
report.write_text(f"""# xh3119 · v2 数据隔离与整条管线复验

主要成绩为课程留出集检测 **55.0267/60**，IOC 代理 **21.5035/30**。raw 检测 **57.3879/60**，IOC 代理 **23.2326/30**。未估计门户效率分。所有位置均相对项目根目录。

## 1. 交付与冻结版本

[改动及产物逐文件清单](../runs/v2/files.txt) · [冻结散列](../runs/v2/frozen.json) · [v1 六文件备份校验](../runs/v2/backup_sha256.csv)

StudentTemplates 内更新四个脚本和两个模型。binaryClassification.py 设二分类阈值及线程，multiClassClassification.py 清空先验修正并设线程，main.py 更新配置，generateIOCReport.py 仅调整 _IMPACTS 和 _IMPACT_COVERAGE。采用紧凑方案 F，两个模型均用 140 轮、31 叶、深度 7、学习率 0.09、min_child_samples=30、random_state=42、deterministic=True、force_col_wise=True、verbosity=-1。训练 4 线程，加载后 n_jobs=1。二分类 140 树，多分类 1,260 树。其他参数沿用固定版本默认值。BINARY_THRESHOLD=0.95，MULTICLASS_OVERRIDE_THRESHOLD=0.95。_CATEGORY_WEIGHTS 为空字典，九类推理乘数均为 1。

{models}

### STUDENT CONFIG 全文

~~~python
# ============================== STUDENT CONFIG ==============================
{cfg}# ============================ END STUDENT CONFIG ============================
~~~

## 2. 重合审计

[逐列取值与格式](../runs/v2/column_audit.csv) · [两键](../runs/v2/keys.json)

以 proto、state、双向字节与包数、TCP 序号、丢包、service、窗口、平均大小及标签组成 17 列锚点，取 raw 中唯一的锚点与课程行配对，得到 20,978 对。锚点本身有筛选偏差，不能从这些配对证明其他行没有修改。初次直接读取为 category 会推断数值，已全部按原始字符串重读后才转 category 并复核 v1 基数。packet_id、两 IP 和三个时间字段在这些配对中全部变化，sport 和 dsport 分别变化 20,918、15,026 次，verdict 变化 1,062 次。source_file 仅 raw 有。上述字段都不进 v1 键。

在 v1 的 43 列上再剔除 dur、Sload、Dload、Sjit、Djit、Sintpkt、Dintpkt、tcprtt、synack、ackdat 的数字写法差异，以及 ct_flw_http_mthd、is_ftp_login、ct_ftp_cmd 的空白填零。sttl、dttl、ct_state_ttl 配对差异各为 0，保留。全体 sttl=31 在 raw 占 1,886,317/2,036,826，在课程占 9,646/30,000，分布变化还受类别比例和抽样影响。30 列宽松键为

{', '.join(loadj('keys.json')['loose'])}

精确匹配课程 2,922、raw 2,759。宽松匹配课程 30,000、raw 155,768，全部排除，含正常 136,866/1,948,901（7.02%，低于 20%）。三份完整 v1 测试文件共有 6,000/47,297 个重合行次（12.69%），扣除 realistic 中重复计入的 448 条攻击后为 5,552/45,297 条原始记录（12.26%）。下表为 v1 测试行的潜在重合，宽松键合并相似流，不能证明同源或推断分数虚增幅度。realistic 攻击来自 attack，small 是子样本，不能简单相加。

{matrix(old,'v1文件 总数 精确 宽松 比例')}

## 3. 类别分布与隔离

按 attack_cat 比例和最大余数分配行配额，组随机打乱后整组取样，尾差用单行组补齐。课程 fit/val/test 为 50/25/25%。为使所有测试正常行可按 9:1 配攻击，正常配额在 fit 与 test 间微调 3 行，val 保持 3,750 对 3,750。raw 按 70/10/20%，训练验证保留全部攻击并等量下采样正常行。raw 两套正常行按键互斥。课程两个视图共用正常行，两域 realistic 的攻击均从本域 test 分层抽取，最小类分别为 raw 10 和课程 1。不同测试视图并非独立样本。CSV 按课程列序重新连续编号。

[泄漏检查](../runs/v2/leakage_audit.json) 的精确和宽松各 16 项均为零，包括 6 个池的全部 15 对和 raw 两个正常子集。采用 pandas 64 位行哈希，极小碰撞风险会合并组。键含真实类别与 Label，标签冲突下的相似特征仍可能跨池。pool_indices.npz 保存原表行号。exact / loose 为匹配子集，old 为 v1 对照。

{table(counts)}

## 4. 预声明与全部实验

[协议](../runs/v2/protocol.md) 在任何 v2 结果前写入并记录 SHA-256 {sha(R/'protocol.md')}。验证按 Label 分别计算动作正确率 N、A，realistic 估计为 0.9N+0.1A，检测 42N+18A。IOC 按真实与预测标记并集计分，正确 DENY 得 1，正确 DROP 的类别命中、影响覆盖各 0.5，其余 0。两层比例 n、a 合成为 18.5n+11.5a。主目标为 raw 的 30% 加课程的 70%，各域检测加代理共 90 分。最终测试直接对三个视图加权，检测 15/15/30，IOC 5/10/15。验证层的线性加权与真实混合样本并集分母不同。

[实验原表](../runs/v2/experiments.csv) 共 12 组。A–G 使用单类影响、等权推理，各自扫描 110 对阈值，2 表示关闭覆盖。树参数依次为轮数、叶数、深度、学习率。效率为两文件总字节或验证推理中位数。搜索第一次启动时 E 尚未完成，待七组完整后统一计算。实验均在候选目录离线比较，一次性部署入选配置后两域官方自检，raw 6,188/6,188，课程 3,089/3,089，均 0 extra，动作和 DROP 类别与模拟逐行相同。

{table(experiments)}

B 得分最高，F 差 0.1809，小于 0.2，节约约 48.6% 文件体积。按宽松键在两域各做两折分组分层，训练侧折逐类尝试 0.6、0.8、1、1.25、1.55、2，重复两轮，另一折检验。留出目标 78.6440 → 78.6711 和 80.1000 → 79.9443，故不采用几何平均修正。合并验证 DROP，行是预测，列是真值。保留自身并加入占比至少 20% 的其他影响。Analysis 加 Backdoor、Exploits，Backdoor 加 Analysis、Exploits，Worms 加 Exploits。Shellcode 中 Exploits 31/160 仍不足 20%。覆盖后代理提高 0.3125，复扫阈值和混淆集合稳定。

{table(tab('final_confusion'))}

[最终阈值全表](../runs/v2/final_grid.csv) 摘录

{grid()}

## 5. 冻结后单次基准

[课程完整日志](../runs/v2/final_course.log) · [raw 完整日志](../runs/v2/final_raw.log)。每域执行一次原版 benchmark.py，借助 runpy 采集子进程指标。六次自检均执行原版 generateIOCReport.py 的检查代码，仅将其中重复启动 main 的调用指向已完成的同路径结果。valid entries、verdict、category、policy_rule、severity、packet fields 全部正确，均为 0 extra。类别分母为所有预测 DROP，包含正常误报。词数为最小/中位/最大。

{matrix(results,'域 视图 正确/总数 检测率 IOC比例 DROP类别 自检 词数')}

混淆表列名用真实动作到预测动作，D 为 DENY，X 为 DROP，P 为 PERMIT。策略精确率和召回率均为 100%。

{matrix(errors,'域 视图 D→D D→X D→P X→D X→X X→P P→D P→X P→P')}

{matrix(overrides,'域 视图 跳过 二分类攻击 覆盖转DROP Normal类DROP')}

阶段时间单位秒，pps 按 metadata 总时长换算，含加载与读写。

{table(pd.DataFrame(timings))}

外部监测仅抓到 Windows venv 启动器，resources.json 的 CPU 和内存无效，不用于结论。改用规定的全新环境 raw realistic 复现进程，ctypes GetProcessMemoryInfo 峰值 230,928,384 字节（220.23 MiB），process_time 5.297 秒，墙钟 5.395 秒，CPU 98.17%，约 3,707 包/秒。该次 warm_up 3.316 秒，主环境 0.763 秒，两者分开记录。离线从 pip 缓存按 requirements 安装，pip check 通过。[逐字节核对](../runs/v2/fresh_compare.json) 两文件相同，已删除 fresh_venv。混淆表读取曾提示 dsport 混合类型，仅取 verdict 统计，不影响推理。

## 6. R.1–R.4 写作素材

- R.1 第 1 问，policy → binary → multiclass。规则优先使 DENY 立即生效，后续可使用二分类结果。
- R.1 第 2 问，多分类按 packet_id 读取 context["stage_results"]["binary"] 的 binary_pred。值为 1 时限制到八类攻击。两域验证中原本最高为 Normal 而被强制切换的均为 0，不能声称本次提高了准确率。测试中 Normal 类 DROP 也为 0。
- R.1 第 3 问，SKIP 为 True，raw realistic 每个模型少处理 590/20,000 行，课程少处理 311/4,170 行。只测得少处理的行数，未推算节省的秒数。
- R.2 第 1–2 问，checkPolicy 用 YAML、proto 和两个端口，协议忽略大小写，两端任一命中闭区间即可。十六进制按基数解析，非法和短横线不匹配。两款 LightGBM 模型文件及参数见第 1 节，共用 43 列：
  {', '.join(features.FEATURE_COLUMNS)}。
  不用 IP、时间或标签，ARP 两端口统一缺失，三列空白补零，其他数值转换失败作缺失。Pipeline 封装 features.build_features、ColumnTransformer、OrdinalEncoder（陌生类别 -1）和分类器。IOC 用 final_action、violated_policy、policy_reason、attack_cat_pred、packet_id、timestamp、两端地址和端口、proto、service、sbytes、dbytes、dur，输出手写 STIX 风格条目。无效端口写短横线，保留协议大小写和时间。
- R.2 第 3 问，策略规则可精确复现，IOC 模板便于控制长度和开销。A 只用 raw，课程检测 49.2464；B 加入课程后 55.3280；C 去 TTL 降到 54.9152。按验证证据保留 TTL，选择同档更小的 F。未做算法间优劣推断。
- R.3 第 1 问，二分类攻击概率达到 0.95 则 DROP，否则仅当多分类预测攻击且置信度至少 0.95 时覆盖。关闭覆盖目标 79.3931，启用为 79.6582，主要收益来自检测。策略 DENY 始终优先。
- R.3 第 2 问，v1 只精确排重且没有课程独立测试。旧 attack 有 3,608/17,297 行潜在重合。v2 先完全剔除重合，课程三分，raw 训练和验证均衡便于分层估计，两域测试来自表 3，realistic 分别 18,000+2,000 与 3,753+417。
- R.3 第 3 问，课程 normal/attack/realistic 为 99.09%/74.51%/96.62%，raw 为 99.62%/86.19%/98.39%。课程 attack 漏放 955 条，正常占九成的视图会淡化漏报。v1 历史 raw 57.6025，v2 新池 57.3879。池、模型及阈值均变化，差值不能归因于泄漏。v1 可能已见 v2 样本，未用它做对照推理。冻结后没有调参。
- R.4 第 1–3 问，在合并验证集非 DENY 上加载同一模型，各线程预热一次再测三次，两模型串行预测，概率差不超过 1e-12。按 CPU 时间选单线程，放弃四线程吞吐；F 牺牲 0.181 验证分换更小文件。模板省去文本模型加载及生成，牺牲表达变化。主环境 raw realistic 多分类用 1.600 秒，报告用 0.027 秒，后台硬件上不能保证相同表现。

{table(threads.drop(columns='trial'))}

## 7. 技术总结

- 格式审计结合锚点匹配，区分数值表示和分布变化。整组分层加最大余数配额，控制类比例并防止共享键跨角色。验证层重加权避免直接用均衡集总准确率。
- F 使用 96,632 行 raw 加 15,000 行课程。按类内 sttl、ct_state_ttl、proto 单元估计课程/原始比例，课程支持不足 8 的归 other，以 0.35+0.65×比值收缩，截到 0.35–4，再按类归一。课程 ×5，基础正负权重各 85,816。多分类另乘 sqrt(总行数/(9×类频数))，上限 8，缓解稀有类劣势，乘后不再保证二元总和相等。
- 协议先于结果，验证两折检查权重迁移能力，按预测行统计决定影响文本，冻结 SHA 后单次基准，避免依据测试结果反复选择。

## 8. 文件与提交范围

只开发使用 tools/v2/（split 审计、partition 切分、train 训练、search 搜索、threads 测速、deploy 部署校验、final 基准、fresh 离线复现、report 汇总），data/v2/（切分数据），runs/v2/（协议、备份、候选、日志与预测），data/V2_REPORT.md（素材）。benchmark.py、环境和缓存不上传。本步没有打包或改名。

Web-Portal 共 13 个文件：xh3119_main.py、xh3119_multiClassClassification.py、xh3119_checkPolicy.py、xh3119_binaryClassification.py、xh3119_generateIOCReport.py、xh3119_warmUp.py、xh3119_helpers.py、xh3119_features.py、requirements.txt、项目根目录 policy.yaml、{files[0]}、{files[1]}、学生撰写的 xh3119_report.md（800–2,500 词）。Gradescope 移除两个模型，另加 token.txt。

## 9. 八项核验

1. 对照备份检查 main 配置外文本、模块 docstring、签名和自测块。benchmark、策略、helpers、features、warmUp、依赖散列保持一致。描述与阈值、条件及验证数字相符。
2. 两个 xh3119 模型均低于 12,000,000 字节，合计 2,138,331 字节。推理只加载，预处理随 Pipeline 保存。无 LLM，无新增包，新环境实测可运行。
3. 两种键各 16 对为零，选择仅用两验证集。测试只各一次 benchmark，额外 raw realistic 仅作指定复现。
4. 协议散列冻结前复核一致，搜索表和实验表均保留。
5. 设置 PYTHONDONTWRITEBYTECODE=1，ST 12 个文件，冻结前后相同，无缓存，六个 metadata 的 extra_files 均为空列表。
6. 使用明确路径与离线缓存，无私有临时目录、外部调用或提交推送。
7. 主环境 .venv/Scripts/python.exe 3.12.10，仅指定复现使用隔离 Python。随机种子 42。
8. 所有新增开发产物分区见第 8 节。历史数据、脚本、报告保留，ST 旧版可由 backup_v1 回退。

## 10. 风险与变更记录

IOC 代理只测动作、类别及模板影响覆盖，无法评估参考报告语义或下一步建议质量。Analysis、Backdoor 在验证 DROP 上分别只有 52/558、46/517 正确，影响文本的额外覆盖不能纠正类别。90/10 是场景假设，硬件不同会改变效率。多次选择造成验证乐观偏差。课程样本在 v1 生命周期内已有接触，所以独立性限于 v2 切分和选型。最终测试后只完成自检、离线复现、清理与报告台账，无生产代码、模型、阈值或数据调整。
""",encoding='utf8')

