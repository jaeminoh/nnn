echo "Lorenz96: enkf vs. linear vs. nonlinear"

Nx=40
forcing=16
noise_level=0.6298
sensor_every=4

python example/Lorenz96/make_data.py --Nx=$Nx --forcing=$forcing --draw_plot=True

python example/Lorenz96/main.py enkf --forcing=$forcing --noise_level=$noise_level \
    --sensor_every=$sensor_every --Nx=$Nx --num_ensembles=100

# for filter_type in "linear" "nonlinear"
# do
#     python example/Lorenz96/main.py nudging --filter_type=$filter_type --forcing=$forcing --noise_level=$noise_level \
#     --sensor_every=$sensor_every --Nx=$Nx --include_training=True --epoch=100    
# done
