# How to use Configs in the GFN project 

- create your config inside `experiments`. If it is a baseline GFN, put in baseline.
    
    - baseline:    baseline GFN configs
        - FILE FORMAT: NxNising_CONDITION#.yaml - the condition should match temperature / Jh etc and number is the experiment number (same numbers should have same held-out temperatures, etc, could have different seeds). 

    - cond_temperature: conditional_ffn and fno tested on held out temperatures
        - temp0 one with only three temperatures trained and one tested, 
        - temp1 and the other with 6 temperatures trained and 3 tested. 

    - cond_jh: conditional_ffn and fno tested on held out field (h) and interaction strength (J) values 

- for local runs: 
    - copy the config file experiments you want to run locally to configs/local
    - run ./scripts/overnight_run_local.sh which runs everything in configs/local

- for cluster runs:
    - sign into the cluster
    - copy the config file experiments that you want to run to configs/cluster
    - un ./scripts/overnight_run_cluster.sh which runs everything in configs/cluster
    