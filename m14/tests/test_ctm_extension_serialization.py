import math
import pytest
from recover_ctm_extension_serialization import serializable_state
from extend_ctm_ppo import choose


def test_undefined_recovery_does_not_change_selection():
    candidates = [{'path':'parent'}, {'path':'new'}]
    stats = {'parent':{'mean':-60.,'n_catastrophic':0,'breakdown_rate':0.,'recovery_rate':math.nan},
             'new':{'mean':-80.,'n_catastrophic':1,'breakdown_rate':.5,'recovery_rate':.2}}
    best, scored = choose(candidates, stats)
    fixed = serializable_state({'candidates':scored,'sumo_dev_return':best['mean']})
    assert fixed['candidates'][0]['recovery_rate'] is None
    assert fixed['candidates'][1]['recovery_rate'] == .2
    assert math.isnan(scored[0]['recovery_rate'])
    assert choose(candidates,{c['path']:c for c in fixed['candidates']})[0]['path'] == best['path']


@pytest.mark.parametrize('candidate', [
    {'mean':math.nan,'breakdown_rate':0.,'recovery_rate':math.nan},
    {'mean':-60.,'breakdown_rate':.1,'recovery_rate':math.nan},
    {'mean':math.inf,'breakdown_rate':0.,'recovery_rate':math.nan},
])
def test_unexpected_nonfinite_values_remain_errors(candidate):
    with pytest.raises(ValueError):
        serializable_state({'candidates':[candidate]})
