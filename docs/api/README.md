# 公开 API

[手册](../README.md) · [入门](../guide/README.md) · [兼容性](../research/README.md)

从 `yawn_inference` 导入。覆盖 87 个公开名称和 127 个调用签名。签名省略实例参数和内部状态。`async` 调用需要 `await`，异步上下文管理器用 `async with`，异步流用 `async for`。默认值显示为 `{}` 的计量映射按实例创建。

## [请求与连接](core.md)

[complete](core.md#complete) · [Route](core.md#route) · [Request](core.md#request) · [Turn](core.md#turn) · [Media](core.md#media) · [Tool](core.md#tool) · [Prompt](core.md#prompt) · [Provider](core.md#provider) · [Client](core.md#client) · [model_capabilities](core.md#model_capabilities) · [ModelCapabilities](core.md#modelcapabilities) · [collect_stream](core.md#collect_stream) · [StreamCollector](core.md#streamcollector) · [RequestQueue](core.md#requestqueue) · [InferenceError](core.md#inferenceerror) · [ProviderUnavailableError](core.md#providerunavailableerror) · [classify_llm_error](core.md#classify_llm_error)

## [有序结果与决策](content.md)

[Completion](content.md#completion) · [Delta](content.md#delta) · [Part](content.md#part) · [Text](content.md#text) · [Citation](content.md#citation) · [Source](content.md#source) · [Artifact](content.md#artifact) · [HostedCall](content.md#hostedcall) · [Invocation](content.md#invocation) · [Discovery](content.md#discovery) · [decide](content.md#decide) · [Question](content.md#question) · [Decision](content.md#decision) · [Answer](content.md#answer) · [Probability](content.md#probability)

## [检索与创作](research.md)

[search](research.md#search) · [fetch](research.md#fetch) · [Region](research.md#region) · [SearchResult](research.md#searchresult) · [Hit](research.md#hit) · [Page](research.md#page) · [web_search](research.md#web_search) · [HostedTool](research.md#hostedtool) · [code_interpreter](research.md#code_interpreter) · [CodeInterpreter](research.md#codeinterpreter) · [embed](research.md#embed) · [Embeddings](research.md#embeddings) · [temporary_store](research.md#temporary_store) · [StoreRef](research.md#storeref) · [Knowledge](research.md#knowledge) · [IndexStatus](research.md#indexstatus) · [image](research.md#image) · [image_generation](research.md#image_generation)

## [文件、语音与视频](media.md)

[upload](media.md#upload) · [temporary_file](media.md#temporary_file) · [FileRef](media.md#fileref) · [OwnedFile](media.md#ownedfile) · [file_info](media.md#file_info) · [delete_file](media.md#delete_file) · [ocr](media.md#ocr) · [Document](media.md#document) · [OCRPage](media.md#ocrpage) · [transcribe](media.md#transcribe) · [Transcript](media.md#transcript) · [synthesize](media.md#synthesize) · [realtime](media.md#realtime) · [VoiceTool](media.md#voicetool) · [VoiceSession](media.md#voicesession) · [VoiceEvent](media.md#voiceevent) · [analyze_video](media.md#analyze_video) · [LocalVideo](media.md#localvideo) · [VideoRead](media.md#videoread) · [Segment](media.md#segment) · [Frame](media.md#frame) · [Clip](media.md#clip) · [VideoEvidence](media.md#videoevidence)

## [后台与批次](jobs.md)

[background](jobs.md#background) · [submit_batch](jobs.md#submit_batch) · [BatchItem](jobs.md#batchitem) · [RemoteJob](jobs.md#remotejob) · [JobItem](jobs.md#jobitem) · [SubmissionUnknown](jobs.md#submissionunknown) · [WaitTimeout](jobs.md#waittimeout)

## [宿主适配与计量](advanced.md)

[Endpoint](advanced.md#endpoint) · [Transport](advanced.md#transport) · [ClientPool](advanced.md#clientpool) · [new_client](advanced.md#new_client) · [request_params](advanced.md#request_params) · [request_completion](advanced.md#request_completion) · [response_deltas](advanced.md#response_deltas) · [message_result](advanced.md#message_result) · [assistant_payload](advanced.md#assistant_payload) · [usage_tokens](advanced.md#usage_tokens) · [combine_usage](advanced.md#combine_usage)
