# Optional engines (Basalt, Strata, ...)

The runner tests llama.cpp by itself. To add another engine, create `engines/<name>.sh`
(copy `example.sh.txt`). The runner calls it twice, for one card and for both cards:

    bash engines/<name>.sh start <gpus> <port>    # e.g. start 0 8090  /  start 0,1 8090
    bash engines/<name>.sh stop  <gpus> <port>

`start` must launch the engine in the background with an OpenAI-compatible API on that port,
and only return (exit 0) once it answers requests. Exit non-zero if it cannot run on those GPUs;
the message is recorded as the result. Copy the launch commands from your earlier repos.
