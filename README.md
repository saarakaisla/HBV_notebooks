# Digitalising A HBV Model with A Repro-ducible Workflow for Parameter Optimiza-tion

**Author:** Saara-Kaisla Kangas  
**Contact:** saara-kaisla.kangas@aalto.fi
**Organization:** Aalto University
**Website:** https://github.com/saarakaisla/hbv_optimization_tool

## Project Overview
The model used in this project is modified semi-distributed HBV-type conceptual rainfall–runoff model. Its general soil-moisture, groundwater-response, and runoff-routing structure follows the HBV/HBV-light formulation described by Seibert and Vis (2012), with implementation modifications following Korteniemi (2024). The snow routine is adapted primarily from the degree-day snow model of Koskela et al. (2012). This project digitalizes this model so it can be used in virtual research environments and reproduced easily by students and researchers. 
    The main challenge with the model has been fragmented, manual workflows, limited automation, and difficulty combining data access, calibration, sensitivity analysis, and visualization in a portable setup. The solution is a container-ready workflow built with Jupyter notebooks that automates data loading from open sources, preprocessing, sensitivity analysis, parameter calibration,  and result visualization for low-lakeness Finnish catchments. This is done by integrating FAST for sensitivity analysis, SCE-UA for calibration, and packaging everything so it runs in a VRE with minimal setup.
    The workflow follows well-known methods: the HBV conceptual model (Bergström, 1970s), the SCE-UA optimization algorithm for hydrologic calibration (Duan et al., 1992), and the FAST approach for global sensitivity analysis (Saltelli et al., 1999). SPOT-PY package by Houska et al. (2015) is used for the sensitivity analysis and optimization. The notebooks are self-documented and versioned on GitHub to support FAIR and reproducible research.
    Research questions:

## Data Sources

Describe your study area, and period of interest. Specify whether training data represents a different location/time period than forecast simulations. Detail the temporal and spatial frequency of your process.

### Test sites
Three catchments were selected for model calibration, one dominated by each of the land-use types: forest, agriculture, and urban. All candidate catchments had to meet three criteria: (1) less than 5% water body cover, to minimize the influence of reservoirs and lakes; (2) a discharge observation point located near the river outlet; and (3) discharge data with a continuous record with no missing values over the study period. 

### Published Data Sources
| Name | Source | Description | Access Method | data DOI/url | metadata DOI/URL | details | data citation |
|------|--------|-------------|---------------|--------------|------------------|---------|---------------|
| valumaalueet | SYKE | catchment divisions | Downloading with a link || https://ckan.ymparisto.fi/dataset/valuma-aluejako | vector, 25ha ||
| clc2018eu25ha | SYKE | CORINE land cover | Downloading with a link ||https://ckan.ymparisto.fi/dataset/corine-maanpeite-2018|||
| hydrologisethavaintopaikat | SYKE | discharge observation points | Downloading with a link | | https://ckan.ymparisto.fi/dataset/hydrologiset-havaintopaikat |||
| precipitation | FMI | gridded daily precipitation | Downloading from URLs | http://fmi-gridded-obs-daily-1km.s3-website-eu-west-1.amazonaws.com/?prefix=Netcdf/RRday/ | https://en.ilmatieteenlaitos.fi/gridded-observations-on-aws-s3 | netCDF files ||
| temperature | FMI | gridded daily temperature | Downloading from URLs | http://fmi-gridded-obs-daily-1km.s3-website-eu-west-1.amazonaws.com/?prefix=Netcdf/Tday/ | https://en.ilmatieteenlaitos.fi/gridded-observations-on-aws-s3 | netCDF files ||
| evapotranspiration | FMI | gridded daily potential evapotranspiration | Downloading from URLs | http://fmi-gridded-obs-daily-1km.s3-website-eu-west-1.amazonaws.com/?prefix=Netcdf/ET0_FAO/ | https://en.ilmatieteenlaitos.fi/gridded-observations-on-aws-s3 | netCDF files||
| snow | FMI | gridded daily snow depth | Downloading from URLs | http://fmi-gridded-obs-daily-1km.s3-website-eu-west-1.amazonaws.com/?prefix=Netcdf/Snow/ | https://en.ilmatieteenlaitos.fi/gridded-observations-on-aws-s3 | netCDF files ||
| discharge | SYKE | daily discharge observations from the discharge point | API |

### Inputs folder
datalinks.txt has three .zip files url that are downloaded but they are not permanent links.

hbv_para.csv has the initial parameters of the model.

## Methods Summary

**Model Framework:** 
Here we used a modified semi-distributed HBV-type conceptual rainfall–runoff model. Its general soil-moisture, groundwater-response, and runoff-routing structure follows the HBV/HBV-light formulation described by Seibert and Vis (2012), with implementation modifications following Korteniemi (2024). The snow routine is adapted primarily from the degree-day snow model of Koskela et al. (2012).
    It is semi-distributed conceptual model and has three land use types (agricultural, forest, urban) and consists of snow routine, soil routine and tri-angular delay function. The model is run for each land use type with its specific parameter set and the outputs are then scaled with the land use fraction. The snow and soil routines are run for hourly steps and delay is applied hourly but the variables are handled as daily rates which are con-verted to hourly in the routines.
    Input data for the model is daily average temperature (°C), precipitation (mm/d) and potential evapotranspiration (mm/d). Also, initial storages and model parameters are needed. There are 20 input parameters for each land-use type which are defined either with literature sources or by calibration. The initial states for the storages are defined with warmup period of two years.

## Repository Structure

| Folder/File | Description |
|-------------|-------------|
| notebooks/ | SE1–SE4 notebooks |
| inputs/ | minimal input data required, note most data should be stored on OGC/FAIR compliant databases and accessed from stable URLs |
| ../raw_data/ | data downloaded from stable URLs/PDIs |
| ../processed_data/ | analysis-ready datasets |
| model_data/ | Saved model outputs, model configuration files, predictions|
| figures/ | Figures, tables, graphs, and data-derivatives (e.g. summary statistics) displayed in manuscript text |
| run_reproducibility.py | Reproducibility wrapper |
| Dockerfile | Reproducible container |
| CITATION.cff | Citation metadata, sourced directly from Zenodo |

## How to Reproduce

### Computational requirements
What operating system, processor type, and processor specifications (RAM, cores, etc).

If GPU processing, specify CUDA version.

### Run the code
```bash
pip install -r requirements.txt
python run_reproducibility.py
```
## Results

Display key figures in `/figures` folder, with description:

![Example](figures/example.png)

## Citation

If you use this software, please cite:

**APA format**

Saara-Kaisla Kangas (2026).
*HBV optimization tool* (Version 0.1.0).
Aalto University.
DOI: 

**BibTeX**

```bibtex
@software hbv_optimization_tool,
  author = Saara-Kaisla Kangas,
  title = HBV optimization tool,
  year = 2026,
  version = 0.1.0,
  doi = ,
  url = https://github.com/saarakaisla/hbv_optimization_tool
}
```
or

[![DOI](https://zenodo.org/badge/DOI/DOI_PENDING.svg)](DOI_PENDING)

## License

MIT

## Contribution Guidelines
Contributions that improve the quality, clarity, and reproducibility of this project are welcome.
* Open an issue before making major or result-affecting changes.
* Keep pull requests focused and clearly describe what changed and why.
* Follow existing code style and update documentation as needed.
* Do not modify code or data used to reproduce published results without discussion.
* Ensure workflows remain reproducible (environment, dependencies, random seeds).
* Do not commit large or restricted datasets; respect data licenses.
By contributing, you agree that your work will be released under the project’s license.

## Notes:
Focus on graphically rich, interactive elements to communicate your research to diverse stakeholders.
[Markdown cheatsheet](https://github.com/adam-p/markdown-here/wiki/markdown-cheatsheet) 
