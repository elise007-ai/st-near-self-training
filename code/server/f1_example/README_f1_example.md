# f1_example: real example for Figure F1 (CPU only)

What it does: picks one IDRiD pool image (CC BY 4.0) by a fixed rule (the median exudate pixel count among pool images holding exudates), reads the R1 teacher seed 0 probability dump for it, and builds the st-none, st-posonly and st-near (f* = 1/128, R = 8 px at 1024 px) labels for the exudate channel with the pinned r5_core. It stops if the st-near label differs from r5_core.build_near. Nothing is trained and no GPU is used. It never overwrites.

Pinned code: r1_core.py sha256 e556dd15..., r5_core.py sha256 9e030ac8... (as in the R6-1 config).

Run, from /opt/data/private/SynFoC/code_1 (next to r1_out), after copying f1_example_pkg.zip there:

    unzip -o f1_example_pkg.zip -d f1_example && bash f1_example/run_f1_example.sh

If r1_out is elsewhere: R1_OUT=/path/to/r1_out bash f1_example/run_f1_example.sh

The script checks the package MANIFEST, the inputs and the Python packages, runs f1_example.py, and writes f1_example_sendback.zip (outputs, run log, both MANIFESTs). Send back f1_example_sendback.zip.

Tested here with bash on a SYNTHETIC mock layout (build_mock_f1.py, not part of the package).
