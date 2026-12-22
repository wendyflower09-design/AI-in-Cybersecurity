from verify import *
def table(d):
    def fmt(x):return (f'{x:.4f}' if isinstance(x,float) else str(x)).replace('|','/')
    def line(row):return '| '+' | '.join(map(fmt,row))+' |'
    return '\n'.join([line(d.columns),line(['---']*len(d.columns)),*[line(row) for row in d.itertuples(index=False,name=None)]])
def segment(name,start,end):
    src=(S/name).read_text(encoding='utf8')
    return src[src.index(start):src.index(end,src.index(start))].strip()
def main():
    frozen=guard()
    before=pd.read_csv(R/'before.csv')
    after={str(p):sha(p).upper() for name in ['v2','rf','lr','mc_only'] for p in (F/'runs'/name).rglob('*') if p.is_file()}
    assert dict(zip(before.Path,before.Hash))==after
    assert len(frozen)==11 and not (S/'__pycache__').exists() and not (R/'fresh_venv').exists()
    eq=pd.read_csv(R/'equivalence.csv')
    assert len(eq)==6 and eq[COLS].sum().sum()==0 and not eq.conflicts.any() and eq.ioc_equal.all()
    checks=load(R/'official.json')
    assert len(checks)==9
    v=load(R/'validation.json')
    times=pd.read_csv(R/'timings.csv')
    assert times.model.tolist()==['M2','A','placeholder']*3
    med=times.groupby('model').median().drop(columns='trial').loc[['M2','A','placeholder']]
    med['model_bytes']=[sum(p.stat().st_size for p in root.glob('*.joblib')) for root in [S,B,M/'pipeline_mc']]
    med.to_csv(R/'medians.csv')
    a=med.loc['A'];m=med.loc['M2'];p=med.loc['placeholder']
    fresh=load(R/'fresh_equal.json')
    for file,h in fresh.items():assert sha(R/'fresh_output'/file)==sha(R/'replay_raw/realistic'/file)==h
    import main as pipeline
    checked=0
    for meta in R.rglob('run_metadata.json'):
        d=load(meta)
        assert d['extra_files']==[]
        if meta.parent.name not in ['backup_A'] and not meta.parent.name.endswith(('_A','_placeholder')):
            assert d['conflict_rule']==pipeline.CONFLICT_RULE_DESCRIPTION
            metadata(meta.parent)
        checked+=1
    save('frozen_m2.json',frozen)
    save('audit.json',dict(protected_files=len(after),metadata=checked,original_A=True,signature_checks=True,extra_files=[]))
    cfg=segment('main.py','# ============================== STUDENT CONFIG','ID = "packet_id"')
    binary=segment('binaryClassification.py','def load_model','if __name__')
    multi=segment('multiClassClassification.py','def classify_multiclass','if __name__')
    warm=(S/'warmUp.py').read_text(encoding='utf8').split('def warm_up(')[1].strip()
    files=['main','multiClassClassification','checkPolicy','binaryClassification','generateIOCReport','warmUp','helpers','features']
    shared=[f'xh3119_{name}.py' for name in files]+['requirements.txt','policy.yaml','xh3119_report.md']
    hashes_table=table(pd.DataFrame([[k,(S/k).stat().st_size,val] for k,val in frozen.items()],columns=['ST 文件','字节','SHA-256']))
    errors=load(R/'id_checks.json')['errors']
    report=F/'data/M2_SWITCH_REPORT.md'
    report.write_text(f"""# xh3119 · M2 提交管线切换与等价性复验

提交代码已改成 policy → multiclass → binary。多分类模型只推理一次，二分类读取已经验证的类别，最终动作与实验 M2 完全一致。没有重新训练或调参。课程检测 **55.36/60**，raw 检测 **57.80/60**。本记录只供开发和撰写报告使用。

## 1. 备份和代码

切换前完整复制 ST 的 12 个文件到 runs/m2_switch/backup_A/，包括两个模型。[备份散列](../runs/m2_switch/backup_A.json) 与 runs/v2/frozen.json 逐项一致。需要回退时应整套恢复，并用原冻结清单复核。当前 ST 删除了已备份的 xh3119_binaryClassification_lgbm.joblib，保留原始多分类模型，减少 211,758 字节。仅以下四个脚本发生变化。

### main.py · STUDENT CONFIG 全文

~~~python
{cfg}
~~~

### binaryClassification.py · 阶段实现

删除独立阈值、joblib 加载和无用路径定义。保留 load_model 函数名和签名，不再调用。按 ID 对齐可避免两个阶段的行顺序差异引起错配。NaN 表示没有独立的二分类概率。

~~~python
{binary}
~~~

### multiClassClassification.py · 固定规则

与 runs/mc_only/pipeline_mc 中该文件逐字节一致。删除 _CATEGORY_WEIGHTS 和反向读取 binary 的逻辑。置信度为所选类别的原始概率。main.merge_results 依据 Normal 与否生成 multiclass_action，阶段函数只返回模板规定的三列。

~~~python
ATTACK_THRESHOLD = 0.95

{multi}
~~~

### warmUp.py · 只加载一个模型

移除独立二分类加载函数的导入和调用。

~~~python
from multiClassClassification import load_model as load_multiclass_model

def warm_up({warm}
~~~

## 2. 验证和复现

### 验证目标与调用次数

将 tools/mc_only/select_mc.py 的 score 函数原样用于新输出，验证两域七个指标均与 [M2_0.95 记录](../runs/mc_only/experiments.csv) 的浮点值相等，验证主目标 **{v['scores']['objective']} /90**。两验证集的八列与实验副本逐值相同，IOC 逐字节相等，动作冲突为零。

{table(pd.DataFrame([v['scores']]))}

在开发进程包装 sklearn Pipeline.predict_proba，记录九类模型收到的行数。不改提交模块。非空批次只预测一次；全 DENY 由 main.run_stage 处理空集，不调用分类器。

{table(pd.DataFrame.from_dict(load(R/'counts.json'),orient='index').rename_axis('输入').reset_index())}

### 测试复验

[课程 benchmark](../runs/m2_switch/replay_course.log) 的 normal、attack、realistic 准确率为 98.96%、76.75%、96.67%；[raw benchmark](../runs/m2_switch/replay_raw.log) 为 99.56%、88.66%、98.57%。两项总分与原 M2 日志一致。六个视图共 {eq.n.sum():,} 行次，视图有重叠。下表 changed_pred 和 changed_action 是相对占位版的二分类字段变化数，均对应原来固定放行、现在输出 DROP 的记录。binary_confidence 仍全部为空。conflicts 比较本次 binary_action 和 multiclass_action，DENY 行二者均空。

{table(eq.drop(columns=COLS))}

八列按 CSV 解码后的原始字符串逐值比较，包括置信度，以下为每列差异数。[逐文件证据](../runs/m2_switch/equivalence.csv)

{table(eq[['domain','case',*COLS]])}

### 官方检查与边界

各次在 ST 直接执行 generateIOCReport.py，valid entries、verdict、category、policy_rule、severity、packet fields 全部 N/N，entries listed 为 N/N 且 0 extra。官方检查生成的预测及 IOC 与对应主运行再次逐字节复核。

{table(pd.DataFrame([[k,f'{n}/{n}',0] for k,n in checks.items()],columns=['输入','每项正确数','extra']))}

runs/step4/boundary.csv 的 7 条记录覆盖 ARP、短横线、0x000b、超范围十六进制、浮点和多条策略。6 条进入分类；命中 POL-1 和 POL-4 的记录另存为全 DENY 输入，两个分类阶段都收到空集，仍输出一条合法 DENY。乱序 ID 12、3、99 对齐为 1、0、0。无前序结果、缺 ID 和重复 ID 均按预期拒绝，消息见 [id_checks.json](../runs/m2_switch/id_checks.json)。

首次单独检查 binaryClassification.py 时，移除旧加载器一并移除了参数解析需要的 pathlib.Path，出现 [NameError](../runs/m2_switch/standalone_expected_error.log)。恢复导入并整理空行后，[独立入口](../runs/m2_switch/standalone_corrected.log) 按预期给出顺序错误。另行复跑两域 benchmark、两个验证集、两个边界输入和全新环境，输出均与首次完整流水线逐字节一致，见 [复查日志](../runs/m2_switch/recheck.log)。计时和调用计数来自恢复导入前的完整流水线，分类逻辑未变。最终散列含此导入。\n\n独立运行 binaryClassification.py 时，保留的模板自测块没有提供 multiclass 输出，会按设计报错 “{errors[0]}”。应通过完整流水线验证这条依赖。没有静默回退或额外预测。

### 全新环境

主命令使用 .venv/Scripts/python.exe，开启 PYTHONDONTWRITEBYTECODE=1。仅复现环节使用新建的 fresh_venv。使用本地 pip 缓存恢复 wheel，离线 pip install --no-index --find-links ... -r StudentTemplates/requirements.txt，[安装日志](../runs/m2_switch/fresh_install.log) 和 [pip check](../runs/m2_switch/fresh_check.log) 均通过。[全新环境运行](../runs/m2_switch/fresh_run.log) 在 raw_test_realistic 上与主环境逐字节相等。已删除 fresh_venv。

{table(pd.DataFrame(list(fresh.items()),columns=['文件','两侧相同的 SHA-256']))}

## 3. 效率

同机对 raw_test_realistic 的 20,000 行，按新 M2、backup_A、占位 M2 顺序循环三轮，新进程分别运行并校验各自的预测和 IOC。各项独立取中位数。[逐轮原始记录](../runs/m2_switch/timings.csv)

{table(med.T.reset_index())}

warm_up、policy、multiclass、binary、report、total 单位秒，来自 metadata。pps 是 20,000/total。wall 和 CPU 从导入 main 前计到返回，pct 为 CPU/wall×100，包含库线程，可能超过 100%。MiB 是工作进程内 ctypes GetProcessMemoryInfo 峰值工作集。第一轮开始时与新环境清理时间接近，单机三轮结果不能保证门户性能。占位版 binary 中位数 {p.binary*1000:.0f} ms，新版 {m.binary*1000:.0f} ms，时间包含 ID 映射和阶段输入复制。

## 4. 冻结和合规

[最终清单](../runs/m2_switch/frozen_m2.json) 共 11 个文件，包括仅开发用的 benchmark.py。

{hashes_table}

- 对照 backup_A，逐文件检查 AST 中模块 docstring、所有函数名、参数及返回标注，以及 __main__ 代码块字节。main.py 仅配置边界内发生变化。benchmark、features、helpers、checkPolicy、generateIOCReport 和 requirements 散列未变。
- 单模型符合 xh3119_multiClassClassification_lgbm.joblib 命名，1,926,573 字节，低于 12 MB，包含预处理。warm_up 只加载，运行无 fit、无外部服务或新依赖。模型散列与冻结 v2 相同。
- {checked} 份本次运行 metadata 的 extra_files 均为 []。新管线的模型列表、阶段顺序、SKIP 和预热开关、冲突规则文字均经程序核对。二分类 ID 对齐、输出 NaN 和动作一致均通过验证。ST 无 __pycache__。
- 复核 runs/v2、runs/rf、runs/lr 和 runs/mc_only 共 {len(after)} 个文件，路径和 SHA-256 均与切换前一致。没有 git commit 或 push。

## 5. 更新后的提交清单

以下为上传名，尚未打包或上传。8 个 Python 文件在 ST 内保持模板原名，上传加 xh3119_ 前缀。requirements.txt 位于 ST，policy.yaml 位于项目根目录，最终报告由学生撰写。

**Web-Portal（12 个）**

{chr(10).join('- '+i for i in shared+[MODEL])}

**Gradescope（12 个）**

{chr(10).join('- '+i for i in shared+['token.txt'])}

## 6. 课程报告素材

- **R.1 第 1 问**。policy 先决定强制 DENY，multiclass 只处理剩余记录并决定类别，binary 必须在其后运行以读取已验证结果。调换阶段顺序省去自建概率缓存和第二次推理。
- **R.1 第 2 问**。binary 按 packet_id 把 context["stage_results"]["multiclass"] 中的 attack_cat_pred 映射回输入，非 Normal 即攻击。旧 A 的反向限制在课程 2,468 次和 raw 5,327 次中合计 7,795 次，实际改变最高概率类别 0 次。新方案移除独立二分类模型。六个测试视图共 {eq.changed_pred.sum():,} 行次从占位二分类 0 改为 1，最终动作变化 0。
- **R.1 第 3 问**。SKIP_CLASSIFICATION_FOR_DENIED=True 避免无效计算，raw realistic 中 590/20,000 条已 DENY，只对 19,410 条做推理；课程 realistic 为 311/4,170 条已 DENY。
- **R.2 第 1 问**。策略根据 YAML、传输协议和任一端口匹配；多分类用 LightGBM 九类概率做 M2 判断；二分类是基于多分类攻击概率的规则判断，不使用独立模型；IOC 对 DENY 和 DROP 用手写 STIX 风格模板生成，未用 LLM。
- **R.2 第 2 问**。唯一模型为上述多分类文件。43 个特征经共享 build_features 和模型内 OrdinalEncoder 等预处理，140 轮、每轮 9 棵树，31 叶、深度 7、学习率 0.09，推理单线程。排除 IP、时间与标签，ARP 端口设缺失，支持十六进制，三列空白计数填零。IOC 使用动作、策略、预测类别和包事实字段。
- **R.2 第 3 问**。验证中 M2 79.93297 对 A 79.65819，差 0.27478，超过预设 0.2 容差。原架构测试中课程检测 55.3573 对 55.0267，raw 为 57.8019 对 57.3879；IOC 代理分别 21.7043 对 21.5035、23.6058 对 23.2326。课程与 raw 的攻击视图少漏 84 和 341 条，但正常视图多误报 5 和 6 条。该比较来自历史架构实验，不能把差异全部归因于 stage_results。
- **R.3 第 1 问**。DENY 优先。对其余包，当 1−P(Normal) ≥ 0.95，选八个攻击类别中概率最高者，否则选 Normal。binary 由该类别决定，resolve_conflict 直接返回 binary_action。两个动作按构造一致，无覆盖阈值。阈值作用于总攻击概率，multiclass_confidence 仍是被选类别本身的概率。
- **R.3 第 2–3 问**。沿用 v2 宽松键隔离和课程三分，normal、attack、realistic 的行数见复验表，realistic 严格 90/10。选型依据是验证目标；本次测试只核对冻结 M2 的等价性，未调整阈值。课程 realistic 提高很小，原架构实验 p=0.864。
- **R.4**。相对 A，binary 从 {a.binary*1000:.0f} ms 到 {m.binary*1000:.0f} ms，total 从 {a.total:.3f} s 到 {m.total:.3f} s，吞吐变化 {(m.pps/a.pps-1):+.2%}，CPU 时间变化 {m.cpu-a.cpu:+.3f} 秒，峰值内存变化 {m.MiB-a.MiB:+.2f} MiB。放弃独立概率及额外拦截路径，节省一个模型的加载和推理。

## 7. 旧材料冲突清单

| 旧材料 | 仅作历史对照的内容 | 最终口径 |
|---|---|---|
| V2_REPORT.md | policy → binary → multiclass，独立二分类阈值 0.95，强制八类、override 0.95，两个模型 | policy → multiclass → binary，唯一的 0.95 是多分类总攻击概率门槛 |
| RF_COMPARISON_REPORT.md | 保留双模型 v2 的结论、2,138,331 字节、原加载和 CPU 数字 | RF 仅是历史替代算法；最终只上传一个多分类模型，效率用本次表 |
| LR_COMPARISON_REPORT.md | 三方排名中的 v2 指 A，LR 的 TTL 系数及规则 | 旧排名不可当作新 M2 测量；LR 系数不属于最终模型 |
| MC_ONLY_COMPARISON_REPORT.md | binary 固定为 0，resolve_conflict 取 multiclass_action，多分类最后运行，提交仍为 A | 二分类从前序结果派生 0/1，最终取 binary_action。动作与 IOC 沿用 M2，性能用新版 |
| 以上历史材料 | A 的 55.03、57.39 及两个模型提交清单 | 本次复现 55.36、57.80，Web-Portal 只含多分类模型，Gradescope 不含模型 |

## 8. 技术、开发文件与限制

- 使用模板只读阶段输出，按 ID 而非行位置关联。重复键、缺包和顺序错误均显式失败。两阶段共享一次判断，避免缓存失效或重复预测。用八列逐值、IOC 字节、调用计数、接口边界检查及干净环境复现分别验证行为、成本和可移植性。
- [开发产物清单](../runs/m2_switch/files.txt) 包括 tools/m2_switch/ 的 verify.py、worker.py、fresh.py、recheck.py、report.py，runs/m2_switch/ 中的 backup_A、日志、边界输入、性能表、输出及冻结记录，还有 data/M2_SWITCH_REPORT.md。全部不提交。ST/benchmark.py 也不提交。
- 测试集为第五次正式使用，已有成绩已知，仅用于等价性复验、指定的效率测量及环境复现。0.95 位于原网格上限，没有证据说明更高阈值如何。多分类模型原为两阶段架构训练和调参，可能限制单模型表现。IOC 为代理分，门户成绩未知。
""",encoding='utf8')
    manifest=R/'files.txt'
    paths={manifest,report,*[p for root in (R,F/'tools/m2_switch') for p in root.rglob('*') if p.is_file()]}
    manifest.write_text('\n'.join(sorted(p.relative_to(F).as_posix() for p in paths))+'\n')
    assert guard()==frozen
    print(len(paths),len(after),checked,med.T)
if __name__=='__main__':main()

