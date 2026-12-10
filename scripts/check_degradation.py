import sys, copy
sys.path.insert(0, 'src')
from swarmlib.config import *
from swarmlib.evaluation import run_experiment

for frac in (0.1, 0.2, 0.25, 0.3):
    s = run_experiment(copy.deepcopy(ScenarioConfig()),
                        AttackConfig(enabled=True, fraction=frac),
                        TrustConfig(enabled=False), log=lambda *a: None)
    print(f'{frac:.0%}: PDR_HIGH={s["pdr"]["HIGH"]:.3f} '
          f'PDR_all={s["pdr_overall"]:.3f} delay={s["delay"]["HIGH"]:.2f}')
