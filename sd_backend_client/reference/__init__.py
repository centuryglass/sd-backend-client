"""Reference data shipped with the package: sourced records about ControlNet, samplers and schedulers.

Each dataset is a folder of TOML records under `data/`, with a README covering its layout and writing rules.
`record_base` holds the parts every dataset shares. `controlnet_records` is the ControlNet schema, and
`controlnet_reference` loads its records and matches backend names to them. `sampling_records` and
`sampling_reference` are the sampler and scheduler schema and loader, internal until their structure is reviewed.
"""
