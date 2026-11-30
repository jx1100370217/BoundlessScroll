# AI 视频制作参考

2026 年 11 月 29 日，从 GitHub 的中英文仓库和代码结果检索真人短剧、分镜、角色和空间连续性、MiniMax H3、Seedance、对白和后期质检。7 组 GitHub 查询的返回结果去重后涉及 236 个仓库，另用网页索引交叉检索。筛选以公开、可检索的结果为范围，优先核对原仓库的技能文件和参考章节。

## 已安装的中文技能

下列七项按技能名称装入本机 Codex。逐项核对了中文 `SKILL.md` 的安装内容。源仓库其余八项主要面向动画或商业展示，与本项目现阶段的真人短剧制作没有独立用途。[上游固定提交](https://github.com/beshuaxian/higgsfield-seedance2-jineng/tree/83dcb10ee38c9694ac0f455ec55a62f2be3b8a14/skills)

- `seedance-cinematic`　先说明观众要看见什么，再排机位和运动。入画时交代空间，演员反应出现后才推近，落幅让观众读到关系变化。[电影技能](https://github.com/beshuaxian/higgsfield-seedance2-jineng/blob/83dcb10ee38c9694ac0f455ec55a62f2be3b8a14/skills/01-cinematic/zh-CN/SKILL.md)
- `seedance-comic-to-video`　把相邻分镜当作同一段表演的连续状态核对。取人物与道具相对位置、视线、动作方向供真人分镜使用。[漫画转视频技能](https://github.com/beshuaxian/higgsfield-seedance2-jineng/blob/83dcb10ee38c9694ac0f455ec55a62f2be3b8a14/skills/04-comic-to-video/zh-CN/SKILL.md)
- `seedance-fight-scenes`　用于虚构冲突的镜头叙事。排起势、遮挡、音点、对手反应和收势。先排能看清双方的镜头，再决定是否需要插镜。[动作场面技能](https://github.com/beshuaxian/higgsfield-seedance2-jineng/blob/83dcb10ee38c9694ac0f455ec55a62f2be3b8a14/skills/05-fight-scenes/zh-CN/SKILL.md)
- `seedance-music-video`　用叙事变化决定入乐、撤乐和留白的位置，再用 ACE-Step 1.5 的 cue 表贴合表演切点。[音乐视频技能](https://github.com/beshuaxian/higgsfield-seedance2-jineng/blob/83dcb10ee38c9694ac0f455ec55a62f2be3b8a14/skills/10-music-video/zh-CN/SKILL.md)
- `seedance-social-hook`　在手机尺寸下检查开头几秒的可读性。用真实尾镜延续出的声画变化、道具或动作吸引注意，时间按本作开场约定执行。[社交开场技能](https://github.com/beshuaxian/higgsfield-seedance2-jineng/blob/83dcb10ee38c9694ac0f455ec55a62f2be3b8a14/skills/11-social-hook/zh-CN/SKILL.md)
- `seedance-fashion-lookbook`　把揭纱、垂坠和材质细节用于婚纱、换装及关键服装道具。先看全件的轮廓和落地位置，再从演员视线切到局部。[服装技能](https://github.com/beshuaxian/higgsfield-seedance2-jineng/blob/83dcb10ee38c9694ac0f455ec55a62f2be3b8a14/skills/13-fashion-lookbook/zh-CN/SKILL.md)
- `seedance-real-estate`　借鉴门框揭示和室内动线。用入口、中轴和同一固定物认清空间，供同场反打和跨门接镜使用。[空间拍摄技能](https://github.com/beshuaxian/higgsfield-seedance2-jineng/blob/83dcb10ee38c9694ac0f455ec55a62f2be3b8a14/skills/15-real-estate/zh-CN/SKILL.md)

## 进一步采用的方法

- **按实际状态接镜。** 把相邻镜的落脚、持物、视线和道具状态写在同一条接点记录里。图板阶段先比对两个姿态，成片阶段改用实际出片的帧号和同期声。同机位续段沿用实际运动上下文。 [Scenario 连续动作分镜](https://github.com/scenario-labs/skills/blob/main/skills/scenario-seedance-storyboard/SKILL.md)
- **先测一段最难的表演。** 估算实际对白、反应和动作时长，用说话人交替、物件状态改变、戏剧转折找切点。人物、场景、道具和声音标明各自的参考职责，用本地 H3 语法和项目原声链提交。 [短剧分镜导演](https://github.com/oiuv/ai-short-drama/blob/main/skills/drama-shot-prompt/SKILL.md) · [MiniMax H3 上游](https://github.com/MiniMax-AI/MiniMax-H3)
- **给关键镜写清落幅。** 在镜头单里写演员的可见选择、摄影机停点及留给下镜的最后状态。用一个主运镜承载一个信息变化，靠导演板对齐表演和剪辑。 [Serge Shima 的视频分镜技能（CC BY 4.0）](https://github.com/smixs/visual-skills/blob/61a60d317f0fa0c3dc98902e58a7cb178838ae3f/video/SKILL.md) · [Cinematic Director 技能](https://github.com/304939905/minimaxH3-ai-video-agent/blob/b48fc4d0b064d3628e3284dcc4c4a9e15d6e2a83/skills/cinematic-director/SKILL.md)
- **补拍先归因。** 先在采用镜头上记录可见的问题和帧段，再查是实图、机位、表演顺序、参考绑定还是切点导致。单次试拍优先只改能验证该原因的一项，与前一版并排核对。 [AI 视频提示词预检](https://github.com/snowfrost/skill-movie/blob/69f6db670ecf305e84f199e418bddbf2c1d988fe/ai-video-prompt-preflight/SKILL.md)
- **质检保留可回查的证据。** 每个采用镜绑定请求、来片、校验值、具体时间段和所见问题。使用自动口型检测时可先用已知偏移检验它能否报出正确方向，再让检测结果定位实看片段。 [CG 视频生成与质检](https://github.com/OpenDCAI/GameFactory-3A/blob/889fcac0dd974cf8eab64a507ece3d5c6ecba7ff/agent_skills/asset_qa/cg_video/SKILL.md) · [gflow 的制作与校验方法](https://github.com/ffroliva/gflow-cli/blob/c014b989d16420d7686ebef9f37c61adfcc06cda/skills/video-production/SKILL.md)

制作时沿用 [项目交付规则](../AGENTS.md)、[工作流说明](../README.md) 和作品制作约定。上游示例的模型参数、平台入口和提示词标签按当前项目的 H3 Ref2VA、`codex_image` 和本机配乐流程转换。
