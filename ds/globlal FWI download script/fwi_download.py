# Script to automate downloading of Global FWI data from Zenodo repositories
# See https://zenodo.org/record/3626193
# Author: Piyush Jain
# Date: 24/01/2020

# Usage
# python fwi_download.py

# edit parameters:
year_start = 2017#1979
year_end = 2018
overwinter_DC = True
variable = "FWI"

###### no need to edit below here: ######

# imports
import requests

# which version of data do we want
suffix = "_owDC"
if not overwinter_DC:
    suffix = "_dDC"

# set up dictionary mapping variable to download paths
dict_paths = {}

#FFMC using default DC start-up
dict_paths["FFMC_dDC"] = "https://zenodo.org/record/3540950/files/no_overwintering_fine_fuel_moisture_code_1979.nc?download=1"

#DMC using default DC start-up
dict_paths["DMC_dDC"] = "https://zenodo.org/record/3540954/files/no_overwintering_duff_moisture_code_1979.nc?download=1"

#DC using default DC start-up
dict_paths["DC_dDC"] = "https://zenodo.org/record/3540959/files/no_overwintering_drought_code_1979.nc?download=1"

#ISI using default DC start-up
dict_paths["ISI_dDC"] = "https://zenodo.org/record/3540946/files/no_overwintering_initial_spread_index_1979.nc?download=1"

#BUI using default DC start-up
dict_paths["BUI_dDC"] = "https://zenodo.org/record/3540942/files/no_overwintering_build_up_index_1979.nc?download=1"

#FWI using default DC start-up
dict_paths["FWI_dDC"] = "https://zenodo.org/record/3540938/files/no_overwintering_fire_weather_index_1979.nc?download=1"

#DSR using default DC start-up
dict_paths["DSR_dDC"] = "https://zenodo.org/record/3540962/files/no_overwintering_daily_severity_rating_1979.nc?download=1"

#FFMC using overwintered DC start-up
dict_paths["FFMC_owDC"] = "https://zenodo.org/record/3540922/files/fine_fuel_moisture_code_1979.nc?download=1"

#DMC using overwintered DC start-up
dict_paths["DMC_owDC"] = "https://zenodo.org/record/3540924/files/duff_moisture_code_1979.nc?download=1"

#DC using overwintered DC start-up
dict_paths["DC_owDC"] = "https://zenodo.org/record/3540926/files/drought_code_1979.nc?download=1"

#ISI using overwintered DC start-up
dict_paths["ISI_owDC"] = "https://zenodo.org/record/3540920/files/initial_spread_index_1979.nc?download=1"

#BUI using overwintered DC start-up
dict_paths["BUI_owDC"] = "https://zenodo.org/record/3540918/files/build_up_index_1979.nc?download=1"

#FWI using overwintered DC start-up
dict_paths["FWI_owDC"] = "https://zenodo.org/record/3539654/files/fire_weather_index_1979.nc?download=1"

#DSR using overwintered DC start-up
dict_paths["DSR_owDC"] = "https://zenodo.org/record/3540928/files/daily_severity_rating_1979.nc?download=1"

# loop through years and download requested variable

for year in range(year_start, year_end+1):
	
	# data url
	url = dict_paths[variable+suffix]
	url = url.replace("1979", str(year))
	# save filename
	fname =  url.split("/")[-1]
	fname = fname.split("?")[0]                                                                                                   
	print("Downloading " + fname)
	# Download the file
	r = requests.get(url)
	with open(fname, 'wb') as f:
		f.write(r.content)


