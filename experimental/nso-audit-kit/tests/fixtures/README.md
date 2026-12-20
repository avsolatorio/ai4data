`spi_subset.csv`: rows 2016 on for nine countries from the World Bank Statistical Performance
Indicators file `03_output_data/SPI_index.csv` (github.com/worldbank/SPI), read 16 Dec 2026.
Licence CC BY 4.0, World Bank. Used only by the self-test, so it runs without a network.

Kit 1.3 fixtures, all used only by the self-test:

- `spi_standards_subset.csv`: SPI 2022 to 2024 rows for Rwanda, South Africa and Ethiopia, columns SPI.D2.1.GDDS, SPI.D5.1.DILG, SPI.D5.5.DIFI and SPI.D5.2.1 to SPI.D5.2.10, from the same SPI file, read 20 Dec 2026 (CC BY 4.0, World Bank).
- `sdmx_sdg_national.xml`: a made-up SDMX 2.1 structure message with a national DSD that has the SDG DSD's 15 dimensions and one that does not.
- `classif_*.txt`, `wb_projects.json`, `crs_16062.csv`: made-up texts and records to test classification matching, World Bank project classification and CRS sums.
- `wb_screen_projects.json`, `wb_verdicts.json`, `wb_doc_P5.txt`, `wb_labels.csv`: the I2 project screen (kit 1.3). P5 has no title or pattern hit but a statistics objective, so only the similarity screen finds it; P6 has no text; the verdict file overrides P2 and confirms P5 with a passage that `check_passages` finds in `wb_doc_P5.txt` (paths are relative to `tests/`).
