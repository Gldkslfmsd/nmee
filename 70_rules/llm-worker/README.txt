LLM workers: Gemma 4 on the GPUs of the cluster as the AI judge of ../rules_server.py

1. The server, on the computer with the public URL:
       ./rules_server.py run --llm worker --url https://the.public.url
   It prints the worker key. The workers are shown on the dashboard.
2. On the cluster, once:
       (umask 077; cat > worker_key.txt)       paste the key, Enter, Ctrl-D
3. Workers, one or more, as jobs of qsubmit; start more of them at any time:
       ./start_workers.sh https://the.public.url 2
   Stop:  scancel --name=llm-worker

The order doesn't matter: a worker waits for the server, and registers again after a restart of the server.
The workers only connect to the server, so the cluster doesn't have to be reachable from outside.
../worker_backend.py is the server side and describes the requests between them.
