

# Predictive Maintenance using Anomaly Detection (NASA CMAPSS)

## **Overview**

This project develops an anomaly detection approach for predictive maintenance 
using turbofan engine data from the NASA CMAPSS dataset.

The model is trained on healthy operating conditions and applied to unseen engines
in the test set.

**Key result:**
The anomaly score shows a strong relationship with remaining useful life
(Spearman correlation ~ 0.6) indicating that the model successfully captures
degradation patterns and generalises to new engines. 

## **Problem Statement**

In many industrial settings, failure labels are unavailable or incomplete.
This makes supervised learning difficult. 

This project addresses the problem using **unsupervised anomaly detection** to:

- learn normal behaviour from healthy engine data
- detect deviations that indicate degradation
- apply the model to unseen engines

## **Dataset**

- Source: NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation)
- Multiple engines with full run-to-failure trajectories
- Each engine contains:
    - operational settings
    - multiple sensor measurements over time
    
Key variable:

- **RUL (Remaining Useful Life)** - used for evaluation only


## **Approach**

This project follows a structured data science workflow

### **1. Exploratory Data Analysis**

- analysis of engine lifetimes
- sensor trend evaluation
- identification of informative sensors
- removal of constant and non-informative features

### **2. Feature Engineering**

Time-series features were created to capture temporal behaviour:

- lag features (previous sensor values)
- rolling statistics (mean, standard deviation)
- change features (difference between cycles)

### **3. Anomaly Detection**

An Isolation Forest model was used:

- trained only on healthy engine states (high RUL)
- learns normal system behaviour
- assigns anomaly scores to all observations

### **4. Evaluation Strategy**

Two evaluation perspectives were used:

**Training data (full lifecycle)**

- early warning detection
- identification of degradation onset

**Test data (unseen engines)**

- relationship between anomaly score and RUL
- randing of engines by criticality
- engine-level aggregation

## **Key Results**

### **1. Degradation Detection**

The anomaly score increases as engines approach failure:

--> the model captures degradation patterns without supervision

### **2. Strong Relationship with RUL**

On the test set
- Spearman correlation ~ **0.6**
- engines with lower RUL tend to have more anomalous behaviour

This demonstrates that the model generalises to unseen engines

### **3. Engine Ranking for Maintenance**

Instead of relying solely on binary alarms, engines can be ranked:

- lower anomaly score --> more critical
- enables prioritisation of maintenance actions

## **Example Visualizations**


### **Average Anomaly Score over Lifetime**

Shows how anomaly scores evolve as engines degrade

![Anomaly Score over lifetime](figures/03_Average_anomaly_score_over_engine_lifetime.png)

### **Engine-Level Ranking**

Illustrates the relationship between anomaly score and RUL

![Engine Ranking vs. RUL](figures/04_Engine_ranking_vs_RUL.png)

### **Example Engine Comparison**

Shows difference between more critical and less critical engines

![Example Engine Comparison](figures/04_Comparison_of_example_engines.png)

## **Business Impact**

The model supports predictive maintenance decisions by:

- identifying degradation trends early
- ranking assets by criticality
- enabling prioritised maintenance planning

This is particularly useful, when assets have not yet reached failure



## **Project Structure**
```
data/
    raw/
    processed
    
notebooks/
    01_data_exploration.ipynb
    02_feature_engineering.ipynb
    03_anomaly_detection.ipynb
    04_business_application.ipynb
    
figures/
    03_Average_anomaly_score_over_engine_lifetime.png
    04_Engine_ranking_vs_RUL.png
    04_Comparison_of_example_engines.png

    
```
## **Technologies Used**

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib


## **Key Takeaway**

This project shows that unsupervised anomaly detection can:

- capture degradation behaviour in time-series data
- generalise to unseen systems
- provide actionable insights for maintenance planning

even without explicit failure labels

## **Future Work**

- evaluation on real-world industrial datasets
- integration of cost-based decision models
- comparison with supervised RUL prediction


