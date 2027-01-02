# Changelog

## [0.11.0](https://github.com/centuryglass/sd-backend-client/compare/v0.10.0...v0.11.0) (2027-01-02)


### ⚠ BREAKING CHANGES

* take a BackendKind in find_preprocessor, and reject anything else in every lookup ([#301](https://github.com/centuryglass/sd-backend-client/issues/301))

### Features

* add find_sampler and find_scheduler lookups, and descriptions on list_samplers and list_schedulers ([#286](https://github.com/centuryglass/sd-backend-client/issues/286)) ([03a57e8](https://github.com/centuryglass/sd-backend-client/commit/03a57e8058411ce0471a9151b44abab565bc6930))
* take a BackendKind in find_preprocessor, and reject anything else in every lookup ([#301](https://github.com/centuryglass/sd-backend-client/issues/301)) ([9a30fa1](https://github.com/centuryglass/sd-backend-client/commit/9a30fa16cdbf5ff8ec8ba09a4583a4ea9c0cbc91))


### Bug Fixes

* **comfyui:** generate the whole batch when load_as_inpainting_model is on ([#263](https://github.com/centuryglass/sd-backend-client/issues/263)) ([987ae5f](https://github.com/centuryglass/sd-backend-client/commit/987ae5f47e2beb535ad543457e7ba2fea276ec4e))
* correct the reversed description of the soft inpainting schedule bias ([#265](https://github.com/centuryglass/sd-backend-client/issues/265)) ([234529a](https://github.com/centuryglass/sd-backend-client/commit/234529a7c01f145d9057ce30dadb8c4b2351509b))
* **discovery:** search Forge Neo's --ckpt-dirs folders for models ([#278](https://github.com/centuryglass/sd-backend-client/issues/278)) ([28fa6f5](https://github.com/centuryglass/sd-backend-client/commit/28fa6f52a1e2256dae3a77b34210616ae2907bac))
* **webui:** accept a fractional refiner_switch_at ([#277](https://github.com/centuryglass/sd-backend-client/issues/277)) ([a1ac351](https://github.com/centuryglass/sd-backend-client/commit/a1ac35142869edaf5b9422e10cf669b9629e9c21))
* **webui:** apply equal mask_blur_x and mask_blur_y values on Forge Neo ([#297](https://github.com/centuryglass/sd-backend-client/issues/297)) ([76c85e6](https://github.com/centuryglass/sd-backend-client/commit/76c85e62cc676c0fdce6194bc99e7ab418f26241))
* **webui:** inpaint the whole image unless inpaint_full_res is set ([#264](https://github.com/centuryglass/sd-backend-client/issues/264)) ([f10c0b8](https://github.com/centuryglass/sd-backend-client/commit/f10c0b8bc120eb0f33a9aed8120c758aea6a41a5))
* **webui:** make hires fix work on Forge, Forge Neo and reForge ([#272](https://github.com/centuryglass/sd-backend-client/issues/272)) ([87e7f42](https://github.com/centuryglass/sd-backend-client/commit/87e7f426ea428241f1df1e4e2fd501aaf25c74c3))


### Documentation

* add the parameter reference dataset's schema, coverage check and stub records ([#259](https://github.com/centuryglass/sd-backend-client/issues/259)) ([0ae303e](https://github.com/centuryglass/sd-backend-client/commit/0ae303e0a5d6d98de3b4877c244a3551750ce429))
* **controlnet:** say to turn Pixel Perfect off in the SDXL T2I-Adapter records ([#298](https://github.com/centuryglass/sd-backend-client/issues/298)) ([b1226c1](https://github.com/centuryglass/sd-backend-client/commit/b1226c1da1e1497012a62128c7b4bc5f8c28a17a))
* correct the cfg_scale and image_cfg_scale docstrings to match their reference records ([#295](https://github.com/centuryglass/sd-backend-client/issues/295)) ([0fd5a3b](https://github.com/centuryglass/sd-backend-client/commit/0fd5a3b6bff39e6a44f6118910ef01e469df9c1b))
* research the ControlNet unit parameter records ([#274](https://github.com/centuryglass/sd-backend-client/issues/274)) ([cc54a66](https://github.com/centuryglass/sd-backend-client/commit/cc54a6655dccd0cdbcec9654ea063f9ba4189e5e))
* research the core sampling parameter records ([#261](https://github.com/centuryglass/sd-backend-client/issues/261)) ([b23b3a7](https://github.com/centuryglass/sd-backend-client/commit/b23b3a7551aa84eb66c71e5c67e5fa594951cd6b)), refs [#253](https://github.com/centuryglass/sd-backend-client/issues/253)
* research the hires fix and upscaling parameter records ([#271](https://github.com/centuryglass/sd-backend-client/issues/271)) ([ecea950](https://github.com/centuryglass/sd-backend-client/commit/ecea95060b740f79e38510986a6f4e1a6bac2ff0))
* research the img2img and inpainting parameter records ([#266](https://github.com/centuryglass/sd-backend-client/issues/266)) ([12ee94c](https://github.com/centuryglass/sd-backend-client/commit/12ee94cf63b0f4e3367d2e5b7c6aa4f735689d0e))
* research the WebUI advanced sampling parameter records ([#279](https://github.com/centuryglass/sd-backend-client/issues/279)) ([f08ce2a](https://github.com/centuryglass/sd-backend-client/commit/f08ce2a48ea16b07f9628019a68a9e9041407e55))

## [0.10.0](https://github.com/centuryglass/sd-backend-client/compare/v0.9.2...v0.10.0) (2026-12-15)


### Features

* **discovery:** find a caller's install environment outside its folder ([#238](https://github.com/centuryglass/sd-backend-client/issues/238)) ([4823031](https://github.com/centuryglass/sd-backend-client/commit/4823031f9d9763614760211a081262b826589df6))

## [0.9.2](https://github.com/centuryglass/sd-backend-client/compare/v0.9.1...v0.9.2) (2026-12-10)


### Bug Fixes

* stop a failed request from keeping its callers alive until a garbage collection ([#235](https://github.com/centuryglass/sd-backend-client/issues/235)) ([ef08dfb](https://github.com/centuryglass/sd-backend-client/commit/ef08dfb33d6284aa7c0b737b92aed962aa0a0948))

## [0.9.1](https://github.com/centuryglass/sd-backend-client/compare/v0.9.0...v0.9.1) (2026-12-10)


### Bug Fixes

* **comfyui:** accept a null device index in /system_stats ([#233](https://github.com/centuryglass/sd-backend-client/issues/233)) ([d739e65](https://github.com/centuryglass/sd-backend-client/commit/d739e6559bae9930e1591279e5e1695bd0dbce42)), closes [#232](https://github.com/centuryglass/sd-backend-client/issues/232)


### Documentation

* **controlnet:** record that the WebUI extensions can't load FaceID Portrait SDXL Unnorm ([#230](https://github.com/centuryglass/sd-backend-client/issues/230)) ([c9a5fe6](https://github.com/centuryglass/sd-backend-client/commit/c9a5fe6732472c46ff2734fe86c31560f232e503))

## [0.9.0](https://github.com/centuryglass/sd-backend-client/compare/v0.8.0...v0.9.0) (2026-12-09)


### Features

* add Backend.kind, and move BackendKind beside the Backend types ([#228](https://github.com/centuryglass/sd-backend-client/issues/228)) ([ccd096b](https://github.com/centuryglass/sd-backend-client/commit/ccd096be236d21e4d38308f40375f7978d0113c4))
* **controlnet:** fill preprocessor setting labels and tooltips from the reference records ([#229](https://github.com/centuryglass/sd-backend-client/issues/229)) ([c412265](https://github.com/centuryglass/sd-backend-client/commit/c41226588829357676ebf4caf797feb0967b3ffb)), closes [#217](https://github.com/centuryglass/sd-backend-client/issues/217)


### Documentation

* adopt IntraPaint's state and kind issue labels and spec-body rule ([#221](https://github.com/centuryglass/sd-backend-client/issues/221)) ([02a1ea8](https://github.com/centuryglass/sd-backend-client/commit/02a1ea8854013da2d5e20c25fad787c81a079664)), closes [#219](https://github.com/centuryglass/sd-backend-client/issues/219)
* port IntraPaint's agent policies for attribution, branches, CI failures and released fixes ([#220](https://github.com/centuryglass/sd-backend-client/issues/220)) ([2ad38ad](https://github.com/centuryglass/sd-backend-client/commit/2ad38ade20f5cd17de5ad1c31a892ae73fa16138))
* research the distilled-model sampler records ([#210](https://github.com/centuryglass/sd-backend-client/issues/210)) ([3ce62ff](https://github.com/centuryglass/sd-backend-client/commit/3ce62ff9b302eee40adc3368422653715072b73c))
* research the newer ComfyUI sampler records ([#213](https://github.com/centuryglass/sd-backend-client/issues/213)) ([48cadd0](https://github.com/centuryglass/sd-backend-client/commit/48cadd0d85ec72979f5e2a1d371cb55ab7d63429))
* research the reForge extra sampler records ([#215](https://github.com/centuryglass/sd-backend-client/issues/215)) ([fccedd5](https://github.com/centuryglass/sd-backend-client/commit/fccedd55c2088f87b8cb4ffe183ee09be4dba89b))
* research the sampler variant records ([#212](https://github.com/centuryglass/sd-backend-client/issues/212)) ([e2d54d1](https://github.com/centuryglass/sd-backend-client/commit/e2d54d1e198193127164528a7e615e0a34c2718b))
* research the scheduler records ([#218](https://github.com/centuryglass/sd-backend-client/issues/218)) ([e1d1fb3](https://github.com/centuryglass/sd-backend-client/commit/e1d1fb386b5136a20dcc2b3dfc66d044bd7ef91f))

## [0.8.0](https://github.com/centuryglass/sd-backend-client/compare/v0.7.0...v0.8.0) (2026-12-03)


### Features

* **controlnet:** describe control types, preprocessors and models in discovery results ([#198](https://github.com/centuryglass/sd-backend-client/issues/198)) ([5aaefec](https://github.com/centuryglass/sd-backend-client/commit/5aaefecbe96d9e2a375c2aad26d5d7e8ca4bf068)), closes [#146](https://github.com/centuryglass/sd-backend-client/issues/146)
* **discovery:** find installed and running backends on the local machine ([#160](https://github.com/centuryglass/sd-backend-client/issues/160)) ([6bc27d3](https://github.com/centuryglass/sd-backend-client/commit/6bc27d311c4b46f5ca09029ab1c5dad614d6eda7)), closes [#156](https://github.com/centuryglass/sd-backend-client/issues/156)
* **discovery:** reuse existing model folders in a managed ComfyUI ([#196](https://github.com/centuryglass/sd-backend-client/issues/196)) ([04f696b](https://github.com/centuryglass/sd-backend-client/commit/04f696b0c00facecaef5ed2429c15d3e34927e40)), closes [#158](https://github.com/centuryglass/sd-backend-client/issues/158)
* **launch:** run a local ComfyUI install as a managed child process ([#162](https://github.com/centuryglass/sd-backend-client/issues/162)) ([ed006ae](https://github.com/centuryglass/sd-backend-client/commit/ed006ae495b21bdcc77c6a2c03aadb30e222422f))
* port OpenCode issue-cache plugin ([#154](https://github.com/centuryglass/sd-backend-client/issues/154)) ([c6ff3b9](https://github.com/centuryglass/sd-backend-client/commit/c6ff3b91c5ced8df53a6700a827f38f1c4ad37b6))
* sampler and scheduler record schema, with stub records for every recorded name ([#206](https://github.com/centuryglass/sd-backend-client/issues/206)) ([420751b](https://github.com/centuryglass/sd-backend-client/commit/420751bd81022efafb3059ad4c4f2f34973ce180))
* ship the ControlNet reference data with a lookup API ([#197](https://github.com/centuryglass/sd-backend-client/issues/197)) ([c048acd](https://github.com/centuryglass/sd-backend-client/commit/c048acda33bdea3db09c334409c8083942fab849))


### Bug Fixes

* **controlnet:** sort ComfyUI's HED, PiDiNet and TEED options into SoftEdge ([#153](https://github.com/centuryglass/sd-backend-client/issues/153)) ([20be17a](https://github.com/centuryglass/sd-backend-client/commit/20be17a61191caf80c820bd3088125fa3b286b49)), closes [#150](https://github.com/centuryglass/sd-backend-client/issues/150)
* **controlnet:** sort pose preprocessors into OpenPose and drop shuffle from SoftEdge ([#151](https://github.com/centuryglass/sd-backend-client/issues/151)) ([afc44da](https://github.com/centuryglass/sd-backend-client/commit/afc44dad06408f784f8cb08ec76ff00425b5f460)), closes [#148](https://github.com/centuryglass/sd-backend-client/issues/148)
* polish the public API surface ([#179](https://github.com/centuryglass/sd-backend-client/issues/179)) ([f02e233](https://github.com/centuryglass/sd-backend-client/commit/f02e233a9bd3ac0b9fa2f3ef6bdecae7d078deba))
* support JSON schemas for diffusion request models ([#187](https://github.com/centuryglass/sd-backend-client/issues/187)) ([d51361c](https://github.com/centuryglass/sd-backend-client/commit/d51361c22cb5080a8c3238d1f9323ee7c38932b1))


### Documentation

* add a ControlNet guide site built from data/controlnet ([#186](https://github.com/centuryglass/sd-backend-client/issues/186)) ([8a2cdb2](https://github.com/centuryglass/sd-backend-client/commit/8a2cdb25760546fd16e1193e1db09e4909a65c0f)), closes [#180](https://github.com/centuryglass/sd-backend-client/issues/180)
* attach field docstrings to pydantic models at runtime ([#190](https://github.com/centuryglass/sd-backend-client/issues/190)) ([b251e81](https://github.com/centuryglass/sd-backend-client/commit/b251e81caa15c12f315ea39785d48677a854dfed)), closes [#169](https://github.com/centuryglass/sd-backend-client/issues/169)
* **controlnet:** add the ControlNet reference data schema and inventory ([#159](https://github.com/centuryglass/sd-backend-client/issues/159)) ([e1326db](https://github.com/centuryglass/sd-backend-client/commit/e1326db0e6b2dda797d093abc1d05a28b70e19b0))
* **controlnet:** research the depth and normals group ([#164](https://github.com/centuryglass/sd-backend-client/issues/164)) ([590cc5f](https://github.com/centuryglass/sd-backend-client/commit/590cc5fac28b9f7200daa2a9cca00f17da7f3627))
* **controlnet:** research the edges and lines group ([#161](https://github.com/centuryglass/sd-backend-client/issues/161)) ([4a6aa91](https://github.com/centuryglass/sd-backend-client/commit/4a6aa91a14e697dedc98e2bf33c6f1c5c44b8bc2))
* **controlnet:** research the image prompting and identity group ([#173](https://github.com/centuryglass/sd-backend-client/issues/173)) ([54ad873](https://github.com/centuryglass/sd-backend-client/commit/54ad873244ee0ddfddb67a9ffc22302d0617f68a))
* **controlnet:** research the image-guided types group ([#168](https://github.com/centuryglass/sd-backend-client/issues/168)) ([05ccb67](https://github.com/centuryglass/sd-backend-client/commit/05ccb67345cd66aa324b1abc3b2a60c90f6010a7))
* **controlnet:** research the pose and faces group ([#166](https://github.com/centuryglass/sd-backend-client/issues/166)) ([2093398](https://github.com/centuryglass/sd-backend-client/commit/2093398e488b1f8c4b9ea1a5dcbd3ec1871a2254))
* **controlnet:** research the SDXL union and QR/illusion group ([#175](https://github.com/centuryglass/sd-backend-client/issues/175)) ([fc6d955](https://github.com/centuryglass/sd-backend-client/commit/fc6d9556a4534b0a6494f0c3bbe0e6328cd6ee18))
* **controlnet:** research the segmentation group ([#167](https://github.com/centuryglass/sd-backend-client/issues/167)) ([3f9b911](https://github.com/centuryglass/sd-backend-client/commit/3f9b91158985cea0f73521999664d349fb3f0faa))
* **controlnet:** write the choosing guides and settle the final open questions ([#177](https://github.com/centuryglass/sd-backend-client/issues/177)) ([1374333](https://github.com/centuryglass/sd-backend-client/commit/1374333523f8ec41f443e227113900e76cc5994d))
* research the core k-diffusion and classic sampler records ([#208](https://github.com/centuryglass/sd-backend-client/issues/208)) ([2de3e67](https://github.com/centuryglass/sd-backend-client/commit/2de3e67ff99e4fae397deaf9213448963b5336ad))
* restructure the README as an introduction that links into the API reference ([#172](https://github.com/centuryglass/sd-backend-client/issues/172)) ([f1441a9](https://github.com/centuryglass/sd-backend-client/commit/f1441a927caa4426e7e76e6ef43e9e1669bf15bd))
* say what agents do when the issue-cache hook didn't run ([#163](https://github.com/centuryglass/sd-backend-client/issues/163)) ([c38dd80](https://github.com/centuryglass/sd-backend-client/commit/c38dd80db3b97287c52e980f2e73577091a62954))

## [0.7.0](https://github.com/centuryglass/sd-backend-client/compare/v0.6.1...v0.7.0) (2026-11-07)


### ⚠ BREAKING CHANGES

* **comfyui:** add temp_uploads option to keep uploaded inputs out of ComfyUI/input

### Features

* **comfyui:** add temp_uploads option to keep uploaded inputs out of ComfyUI/input ([bc32f0b](https://github.com/centuryglass/sd-backend-client/commit/bc32f0b8b449ee4a6ef2ef7a099e99c7d3e36a22))

## [0.6.1](https://github.com/centuryglass/sd-backend-client/compare/v0.6.0...v0.6.1) (2026-11-06)


### Bug Fixes

* **comfyui:** send results to the server's temp folder unless saving is requested ([#139](https://github.com/centuryglass/sd-backend-client/issues/139)) ([b907b0a](https://github.com/centuryglass/sd-backend-client/commit/b907b0add874cb7c4308ee5059bb165a02fa9c75))

## [0.6.0](https://github.com/centuryglass/sd-backend-client/compare/v0.5.0...v0.6.0) (2026-11-05)


### Features

* optionally return uncomposited inpainting results with their compositing masks ([#137](https://github.com/centuryglass/sd-backend-client/issues/137)) ([1c6ef4c](https://github.com/centuryglass/sd-backend-client/commit/1c6ef4cc26b13cac854cecdfa95105c2c073cb21))


### Bug Fixes

* keep closed issues out of the session-start issue index ([#133](https://github.com/centuryglass/sd-backend-client/issues/133)) ([f379535](https://github.com/centuryglass/sd-backend-client/commit/f37953558ff1e66bcd346af03572aae1e7d014cb))

## [0.5.0](https://github.com/centuryglass/sd-backend-client/compare/v0.4.0...v0.5.0) (2026-10-15)


### ⚠ BREAKING CHANGES

* support soft inpainting on both backends ([#126](https://github.com/centuryglass/sd-backend-client/issues/126))

### Features

* **comfyui:** report overall progress across Ultimate SD Upscale tiles ([#124](https://github.com/centuryglass/sd-backend-client/issues/124)) ([909fcdb](https://github.com/centuryglass/sd-backend-client/commit/909fcdb496913e3e8f6e5e4181820bc4316ee008))
* support soft inpainting on both backends ([#126](https://github.com/centuryglass/sd-backend-client/issues/126)) ([9795931](https://github.com/centuryglass/sd-backend-client/commit/9795931401b6733817a78afb3911e27da94e8067))

## [0.4.0](https://github.com/centuryglass/sd-backend-client/compare/v0.3.0...v0.4.0) (2026-10-12)


### ⚠ BREAKING CHANGES

* composite ComfyUI inpainting results onto the source image ([#119](https://github.com/centuryglass/sd-backend-client/issues/119))
* apply mask_blur on ComfyUI and return the blurred mask ([#113](https://github.com/centuryglass/sd-backend-client/issues/113))
* add ParameterDef.display_name, keep description for tooltips ([#114](https://github.com/centuryglass/sd-backend-client/issues/114)) ([94155bd](https://github.com/centuryglass/sd-backend-client/commit/94155bd0b3c3db6646146504a09189494608b8b0)), closes [#109](https://github.com/centuryglass/sd-backend-client/issues/109)

### Features

* add ParameterDef.display_name, keep description for tooltips ([#114](https://github.com/centuryglass/sd-backend-client/issues/114)) ([94155bd](https://github.com/centuryglass/sd-backend-client/commit/94155bd0b3c3db6646146504a09189494608b8b0)), closes [#109](https://github.com/centuryglass/sd-backend-client/issues/109)
* apply mask_blur on ComfyUI and return the blurred mask ([#113](https://github.com/centuryglass/sd-backend-client/issues/113)) ([9c5fbc4](https://github.com/centuryglass/sd-backend-client/commit/9c5fbc4a085425363a7dfef8b655bce35e4e2af2))
* **comfyui:** add ComfyUiWebservice.list_model_configs ([#111](https://github.com/centuryglass/sd-backend-client/issues/111)) ([73c9106](https://github.com/centuryglass/sd-backend-client/commit/73c9106c6001f608e977a342b041a91bc2cc9600))
* composite ComfyUI inpainting results onto the source image ([#119](https://github.com/centuryglass/sd-backend-client/issues/119)) ([cf8841e](https://github.com/centuryglass/sd-backend-client/commit/cf8841e47b49b73266343494eb9adb0ec23f16ca))
* support "inpaint only masked" (inpaint_full_res) on ComfyUI ([#120](https://github.com/centuryglass/sd-backend-client/issues/120)) ([c9a9aad](https://github.com/centuryglass/sd-backend-client/commit/c9a9aad5a4ebd0efb09d0789ffaf7a001614d125))


### Bug Fixes

* **comfyui:** resize in pixel space in the tiled VAE upscale fallback ([#123](https://github.com/centuryglass/sd-backend-client/issues/123)) ([529b0c8](https://github.com/centuryglass/sd-backend-client/commit/529b0c83fdc835b335c3e00c4a20bdbf31936287))

## [0.3.0](https://github.com/centuryglass/sd-backend-client/compare/v0.2.1...v0.3.0) (2026-10-09)


### ⚠ BREAKING CHANGES

* reject unknown fields in parameter models ([#93](https://github.com/centuryglass/sd-backend-client/issues/93))
* give GenerationResult the same seeds, images and control maps on both backends ([#83](https://github.com/centuryglass/sd-backend-client/issues/83))
* A1111Webservice.submit_img2img takes one DiffusionParams with the image in init_images and the mask in mask, and submit_txt2img's parameter is renamed diffusion_params.
* validate generation parameters in the pydantic models ([#77](https://github.com/centuryglass/sd-backend-client/issues/77))
* give sampler, scheduler, img2img size and denoising one meaning on both backends ([#70](https://github.com/centuryglass/sd-backend-client/issues/70))
* **comfyui:** name uploads by content hash so queued jobs keep their images ([#69](https://github.com/centuryglass/sd-backend-client/issues/69))
* add a package exception hierarchy ([#67](https://github.com/centuryglass/sd-backend-client/issues/67))

### Features

* add a Backend interface that both clients implement ([#81](https://github.com/centuryglass/sd-backend-client/issues/81)) ([108ad89](https://github.com/centuryglass/sd-backend-client/commit/108ad89652b1ebbaea8226aae4bc3f53879aa20c)), closes [#36](https://github.com/centuryglass/sd-backend-client/issues/36)
* add a package exception hierarchy ([#67](https://github.com/centuryglass/sd-backend-client/issues/67)) ([f8f8dc8](https://github.com/centuryglass/sd-backend-client/commit/f8f8dc86444798462e25122199d1d9e85286dda7))
* add command-line example scripts ([#100](https://github.com/centuryglass/sd-backend-client/issues/100)) ([f0f43ea](https://github.com/centuryglass/sd-backend-client/commit/f0f43ea12139b29a7a0a187b73be982407d20a08))
* export the ControlNet None placeholders and WebUI parameter-key constants ([#104](https://github.com/centuryglass/sd-backend-client/issues/104)) ([d3d8dfc](https://github.com/centuryglass/sd-backend-client/commit/d3d8dfcd518ce300d46f1feb1a46394e725bf9f7))
* export the supported API from the package root ([#86](https://github.com/centuryglass/sd-backend-client/issues/86)) ([ecd4f31](https://github.com/centuryglass/sd-backend-client/commit/ecd4f31f3420bbaf02d9e3d061053ee58297a1df)), closes [#24](https://github.com/centuryglass/sd-backend-client/issues/24)
* give GenerationResult the same seeds, images and control maps on both backends ([#83](https://github.com/centuryglass/sd-backend-client/issues/83)) ([8d0c125](https://github.com/centuryglass/sd-backend-client/commit/8d0c12553242f1149dd5422594bd16c64243ee61)), closes [#40](https://github.com/centuryglass/sd-backend-client/issues/40)
* give sampler, scheduler, img2img size and denoising one meaning on both backends ([#70](https://github.com/centuryglass/sd-backend-client/issues/70)) ([4c82771](https://github.com/centuryglass/sd-backend-client/commit/4c827710b0941f64d8fc888e1ad1914c18fe621d)), closes [#39](https://github.com/centuryglass/sd-backend-client/issues/39)
* list models, options and capabilities the same way on both backends ([#84](https://github.com/centuryglass/sd-backend-client/issues/84)) ([ecc3ae9](https://github.com/centuryglass/sd-backend-client/commit/ecc3ae9b7f3cd981350496bbf0da2fa0473b1d32))
* run upscaling and ControlNet preprocessor previews through generation handles ([#82](https://github.com/centuryglass/sd-backend-client/issues/82)) ([3a837ae](https://github.com/centuryglass/sd-backend-client/commit/3a837ae1ba9a0baec0ff2f2666466ad58027190a)), closes [#37](https://github.com/centuryglass/sd-backend-client/issues/37)
* validate generation parameters in the pydantic models ([#77](https://github.com/centuryglass/sd-backend-client/issues/77)) ([19db2a8](https://github.com/centuryglass/sd-backend-client/commit/19db2a870e92881adf8339aacb0c2ab68050c95e)), closes [#26](https://github.com/centuryglass/sd-backend-client/issues/26)
* **webui:** support Forge Neo and record contract fixtures for every WebUI fork ([#88](https://github.com/centuryglass/sd-backend-client/issues/88)) ([10d3bd4](https://github.com/centuryglass/sd-backend-client/commit/10d3bd4eee513ed61a16f94422f8edc13d811c54))


### Bug Fixes

* allow model fields on supported pydantic versions ([#72](https://github.com/centuryglass/sd-backend-client/issues/72)) ([55595fd](https://github.com/centuryglass/sd-backend-client/commit/55595fdcb7a26f597e4028b6e31d2a19dc06e24c)), closes [#66](https://github.com/centuryglass/sd-backend-client/issues/66)
* **comfyui:** apply CLIP skip in latent upscale workflows ([#102](https://github.com/centuryglass/sd-backend-client/issues/102)) ([1381899](https://github.com/centuryglass/sd-backend-client/commit/1381899b14eea622300cbbbec42bac685bb396ca))
* **comfyui:** apply LoRA and hypernetwork prompt tags instead of dropping them ([#76](https://github.com/centuryglass/sd-backend-client/issues/76)) ([93c4f95](https://github.com/centuryglass/sd-backend-client/commit/93c4f95735f859fa7fdc438bbc5e37472e8b8dc5)), closes [#16](https://github.com/centuryglass/sd-backend-client/issues/16)
* **comfyui:** end waits on lost jobs, report failure reasons and live progress ([#78](https://github.com/centuryglass/sd-backend-client/issues/78)) ([6698c87](https://github.com/centuryglass/sd-backend-client/commit/6698c874c4cafe7b8ce7e026f5cbbae37b776934)), closes [#19](https://github.com/centuryglass/sd-backend-client/issues/19)
* **comfyui:** name uploads by content hash so queued jobs keep their images ([#69](https://github.com/centuryglass/sd-backend-client/issues/69)) ([e4dcf67](https://github.com/centuryglass/sd-backend-client/commit/e4dcf6783128472f4efb696280cbbb00502895ce)), closes [#15](https://github.com/centuryglass/sd-backend-client/issues/15)
* **comfyui:** save generated images with a visible filename prefix ([#87](https://github.com/centuryglass/sd-backend-client/issues/87)) ([0ceea6c](https://github.com/centuryglass/sd-backend-client/commit/0ceea6c210fdb6695001e285434d933b6ddf9e32)), closes [#74](https://github.com/centuryglass/sd-backend-client/issues/74)
* **controlnet:** always send preprocessor defaults for optional parameters ([#101](https://github.com/centuryglass/sd-backend-client/issues/101)) ([d49efa0](https://github.com/centuryglass/sd-backend-client/commit/d49efa07e9539347db1527ca586bb15e912b4d77)), closes [#98](https://github.com/centuryglass/sd-backend-client/issues/98)
* reject unknown fields in parameter models ([#93](https://github.com/centuryglass/sd-backend-client/issues/93)) ([97b295c](https://github.com/centuryglass/sd-backend-client/commit/97b295c98cbd68d63c7191b09222e4c2006969c4))
* **webui:** support Forge's sampler, style and built-in ControlNet responses ([#85](https://github.com/centuryglass/sd-backend-client/issues/85)) ([be67768](https://github.com/centuryglass/sd-backend-client/commit/be67768901177be0e5aa083daf46748749f52740))


### Documentation

* add a review checklist for the integration tests' saved images ([#73](https://github.com/centuryglass/sd-backend-client/issues/73)) ([7da5d07](https://github.com/centuryglass/sd-backend-client/commit/7da5d07ba2a5a8dfe991765507faab8766756c0f))
* publish an API documentation site to GitHub Pages ([#91](https://github.com/centuryglass/sd-backend-client/issues/91)) ([5cf60de](https://github.com/centuryglass/sd-backend-client/commit/5cf60de06f94f2dfe5c53a9d4064227cac19575f))
* rewrite the README around the public API and check its examples in CI ([#89](https://github.com/centuryglass/sd-backend-client/issues/89)) ([7f7a184](https://github.com/centuryglass/sd-backend-client/commit/7f7a184dac32cb4b6105db02310ac9988edde01c))

## [0.2.1](https://github.com/centuryglass/sd-backend-client/compare/v0.2.0...v0.2.1) (2026-10-06)


### Bug Fixes

* bound HTTP timeouts, encode query params, strip trailing slashes and use wss for https ([#59](https://github.com/centuryglass/sd-backend-client/issues/59)) ([0137119](https://github.com/centuryglass/sd-backend-client/commit/0137119a2f8764c1c5e1e9ba58d3ca05e0b4de0a))
* **comfyui:** keep combo option lists on ComfyUI preprocessor parameters ([#58](https://github.com/centuryglass/sd-backend-client/issues/58)) ([dfaf613](https://github.com/centuryglass/sd-backend-client/commit/dfaf613dfa0523070c217f0fc55e02be3898f780)), closes [#34](https://github.com/centuryglass/sd-backend-client/issues/34)
* **webui:** select the checkpoint from sd_model_name ([#61](https://github.com/centuryglass/sd-backend-client/issues/61)) ([9f2585a](https://github.com/centuryglass/sd-backend-client/commit/9f2585abc88176f9b0ba32bb93dc8e7e749f3f89)), closes [#38](https://github.com/centuryglass/sd-backend-client/issues/38)

## [0.2.0](https://github.com/centuryglass/sd-backend-client/compare/v0.1.0...v0.2.0) (2026-10-06)


### ⚠ BREAKING CHANGES

* remove dead code and UI leftovers from the IntraPaint extraction ([#55](https://github.com/centuryglass/sd-backend-client/issues/55))
* rename the package to sd_backend_client ([#52](https://github.com/centuryglass/sd-backend-client/issues/52))
* **comfyui:** treat opaque/white as the region to change in inpainting masks ([#48](https://github.com/centuryglass/sd-backend-client/issues/48))

### Features

* ship a py.typed marker so type checkers read the package's annotations ([#53](https://github.com/centuryglass/sd-backend-client/issues/53)) ([f1f9533](https://github.com/centuryglass/sd-backend-client/commit/f1f95331216efe771adc399f7812fb80e913fa04)), closes [#5](https://github.com/centuryglass/sd-backend-client/issues/5)


### Bug Fixes

* **comfyui:** avoid invalid graphs for ControlNet units without image or model ([#45](https://github.com/centuryglass/sd-backend-client/issues/45)) ([56be032](https://github.com/centuryglass/sd-backend-client/commit/56be032301d0290bae656ee314de285f6a22e3d5))
* **comfyui:** make model config auto-detection robust to dot-less entries ([#44](https://github.com/centuryglass/sd-backend-client/issues/44)) ([2b7e8de](https://github.com/centuryglass/sd-backend-client/commit/2b7e8def9504c70ec8e86a1a4bfd3b9d37d36195))
* **comfyui:** resize upscale output to the requested size and apply the upscale model ([#49](https://github.com/centuryglass/sd-backend-client/issues/49)) ([b8489a9](https://github.com/centuryglass/sd-backend-client/commit/b8489a91c53b6432096736b91c3113bbb34e3605))
* **comfyui:** serialize FreeMemoryRequest in free_memory ([#43](https://github.com/centuryglass/sd-backend-client/issues/43)) ([6548742](https://github.com/centuryglass/sd-backend-client/commit/65487421a7d87364467054404461ac7e6ac4111f))
* **comfyui:** treat opaque/white as the region to change in inpainting masks ([#48](https://github.com/centuryglass/sd-backend-client/issues/48)) ([f024a59](https://github.com/centuryglass/sd-backend-client/commit/f024a591027e78acc0566564d545a2ec0a874f8e))
* stop creating directories at import time ([#42](https://github.com/centuryglass/sd-backend-client/issues/42)) ([a9feb6a](https://github.com/centuryglass/sd-backend-client/commit/a9feb6ae5e40c66a964e442b6807353d2d95f301))
* **webui:** bound the 401 retry loops and validate credentials against /sdapi ([#46](https://github.com/centuryglass/sd-backend-client/issues/46)) ([02c9bd5](https://github.com/centuryglass/sd-backend-client/commit/02c9bd50a82e6e4e1307c440164f3bb48a2acf42))
* **webui:** read ControlNet module details from the A1111 extension's module_detail key ([#56](https://github.com/centuryglass/sd-backend-client/issues/56)) ([65eae80](https://github.com/centuryglass/sd-backend-client/commit/65eae80d8613562d1be3de2ae5c787703f1cef2b)), closes [#50](https://github.com/centuryglass/sd-backend-client/issues/50)
* **webui:** send inpainting masks as opaque grayscale ([#6](https://github.com/centuryglass/sd-backend-client/issues/6)) ([a60ce40](https://github.com/centuryglass/sd-backend-client/commit/a60ce4085eef357afa85cb701ab049bbbaec3b7d))
* **webui:** stop request methods mutating the caller's DiffusionRequestBody ([#47](https://github.com/centuryglass/sd-backend-client/issues/47)) ([b91fc02](https://github.com/centuryglass/sd-backend-client/commit/b91fc022299fac3e6134270a7cb23f4f2799f4d5))


### Documentation

* add contributing guide, security policy, issue and PR templates ([#54](https://github.com/centuryglass/sd-backend-client/issues/54)) ([78df9af](https://github.com/centuryglass/sd-backend-client/commit/78df9afc06f679317675843d40a12ec0016ac409)), closes [#32](https://github.com/centuryglass/sd-backend-client/issues/32)


### Code Refactoring

* remove dead code and UI leftovers from the IntraPaint extraction ([#55](https://github.com/centuryglass/sd-backend-client/issues/55)) ([adf24ab](https://github.com/centuryglass/sd-backend-client/commit/adf24ab1ec7207acedfc3587be6399154247c966)), closes [#27](https://github.com/centuryglass/sd-backend-client/issues/27)
* rename the package to sd_backend_client ([#52](https://github.com/centuryglass/sd-backend-client/issues/52)) ([4e4ef24](https://github.com/centuryglass/sd-backend-client/commit/4e4ef242aaab84a4d725a3a24718f3ef7fd56ff5)), closes [#8](https://github.com/centuryglass/sd-backend-client/issues/8)
