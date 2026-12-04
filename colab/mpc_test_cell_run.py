# Stream child output explicitly: inherited stdout can be hidden by Colab.
import signal
with (RUN/'notebook_supervisor.log').open('a',buffering=1) as supervisor_log:
    process = subprocess.Popen([sys.executable,'-u',str(LAUNCHER),'run','--out',str(RUN)],
                               cwd=ROOT,text=True,bufsize=1,
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    try:
        for line in process.stdout:
            print(line,end='',flush=True)
            supervisor_log.write(line)
    except KeyboardInterrupt:
        print('Stopping the supervisor and its workers; completed episodes are retained.',flush=True)
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        process.wait(timeout=30)
        raise
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code,process.args)
