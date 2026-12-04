"""The worker must preserve the request but execute only its assigned seed."""
import json
import pytest
import run_ctm_extension_worker as worker

@pytest.mark.parametrize('seed', [0, 1, 2])
def test_worker_isolation(tmp_path, monkeypatch, seed):
    ext = worker.ext
    monkeypatch.setattr(ext.base, 'ROOT', tmp_path)
    parent = tmp_path / 'parent'
    parent.mkdir()
    (parent / 'request.json').write_text(json.dumps({'store':'store','torch_threads':2}))
    (tmp_path / 'cost.json').write_text('{}')
    calls = []
    monkeypatch.setattr(ext, 'request', lambda args, *rest: {'seeds': list(args.seeds)})
    monkeypatch.setattr(ext, 'train_seed', lambda args, parent, out, s: calls.append(('train',s,list(args.seeds))))
    monkeypatch.setattr(ext.base, 'evaluate', lambda args, out: calls.append(('evaluate',list(args.seeds))))
    monkeypatch.setattr(ext, 'report', lambda args, out, cost: calls.append(('report',list(args.seeds))))
    monkeypatch.setattr(worker.sys, 'argv', ['worker',str(seed),'--parent','parent','--out','out','--cost-basis','cost.json','--seeds','0','1','2'])
    worker.main()
    assert calls == [('train',seed,[seed]),('evaluate',[seed]),('report',[seed])]
    assert json.loads((tmp_path/'out/request.json').read_text())['seeds']==[0,1,2]
    assert not (tmp_path/'out/driver.lock').exists()
