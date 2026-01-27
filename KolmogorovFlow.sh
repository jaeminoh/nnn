echo "Kolomogorov Flow: enkf vs. linear vs. nonlinear"

noise_level=1.0
sensor_every=4

JAX_ENABLE_X64=True python example/KolmogorovFlow/make_data.py
python example/KolmogorovFlow/main.py enkf --num_ensembles=100 --sensor_every=$sensor_every --noise_level=$noise_level

# for filter_type in "nonlinear" "linear"
# do
#     python example/KolmogorovFlow/main.py nudging --filter_type=$filter_type --sensor_every=$sensor_every \
#     --noise_level=$noise_level --include_training=True
# done