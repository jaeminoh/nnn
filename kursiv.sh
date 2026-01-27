echo "Kursiv: enkf vs. linear vs. nonlinear"

filter_types=("linear" "nonlinear")

noise=0.5
sensor_every=4
method="etdrk4"

python example/kursiv/make_data.py --draw_plot=True
python example/kursiv/main.py enkf --noise_level=$noise --sensor_every=$sensor_every \
    --num_ensembles=100
# for i in {0..1}
# do
#     filter_type=${filter_types[$i]}
#     #method=${methods[$i]}
#     #inner_step=${inner_steps[$i]}
#     python example/kursiv/main.py nudging --filter_type=$filter_type --method=$method --sensor_every=$sensor_every \
#     --noise_level=$noise --include_training=True
#     #cp data/Kursiv_${filter_type}_Noise${noise}Obs${sensor_every}Rank20_test2.npz ../../figures/data/kursiv_${filter_type}.npz
# done