#!/bin/bash
for i in {1..4}
do
    scp charon:/home/a11btasa/rsc_results_speed_up/input_n_8_$i/simulation_output_Rough_Surface_Contact_Simulation_run_by_MIRCO.csv .
    mv simulation_output_Rough_Surface_Contact_Simulation_run_by_MIRCO.csv simulation_output_Rough_Surface_Contact_Simulation_run_by_MIRCO_${i}_2.csv
    # echo simulation_output_Rough_Surface_Contact_Simulation_run_by_MIRCO_${i}_2.csv
done