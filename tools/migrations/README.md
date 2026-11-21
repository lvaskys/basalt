# Migration

`basalt_v1_to_v2.py` writes a version 2 `.basalt` file with the original weights. It builds `hc8` from the file's own
hyper-connection matrices and drops the old expert profile. The original five-column Gyro layout is upgraded to v8
using its existing Hadamard section and the legacy pack's shared gate and up type.

```sh
python3 tools/migrations/basalt_v1_to_v2.py Qwen3.8-FN-NVFP4.basalt Qwen3.8-FN-NVFP4.v2.basalt
```

It needs Python 3.10+ with numpy. The default uses disk space for a second copy. On a reflink-capable filesystem with
GNU `cp`, pass `--reflink` to create a separate output with shared extents for the preserved sections. The migrator
verifies the preserved sections' SHA-256 hashes. See the [file format changelog](../../docs/basalt-file-changelog.md).

`config_v1_to_v2.py` turns a single-model server config (`"server"` naming the model, `"engine"` its flags) into the v2
shape with `"models"`, which is what the server reads ([configuration](../../docs/configuration/models.md)). The old file
is only read: it prints the new one, or writes it to a new file with `-o`.

```sh
python3 tools/migrations/config_v1_to_v2.py basalt_config.json -o basalt_config.v2.json
```
