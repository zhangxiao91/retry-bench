"""Open generation companion. No real chats, no external grading service."""

import json, random, os, torch, shutil
from peft import PeftModel

prompts = [
    (
        "宿舍里四个人第一次见面，没有道具，想玩一个三分钟的破冰游戏。",
        "每个人轮流说两件真事和一件假事，让其他人猜哪件是假的。",
        "猜真假",
    ),
    (
        "咖啡店不能打折，想让独自来的人也有理由和陌生人说上一句话。",
        "在桌上放带有聊天问题的小卡片，愿意交流的人可以抽一张。",
        "抽问题或话题卡",
    ),
    (
        "我想用纸和笔给远方的朋友送一件能互动的生日礼物。",
        "画一张迷宫，把生日祝福藏在出口。",
        "走迷宫",
    ),
    (
        "旧纸箱不想扔，给室内的猫做件不用电的小玩具。",
        "在箱子上开几个洞，拿玩具从洞里探出来给猫扑。",
        "从洞里伸出物体让猫扑",
    ),
    (
        "在小区办一次不用花钱的旧书交换，怎样让陌生人愿意参与？",
        "给书包上纸，写三条线索，让大家盲选。",
        "遮住书名盲选",
    ),
    (
        "给总在睡前刷手机的人设计一个今晚就能实行的微小改变，不装软件。",
        "把手机放到卧室外充电。",
        "改变手机位置或拉开距离",
    ),
    (
        "想在公园拍一张体现时间流逝的照片，只有手机，不用后期。",
        "拍下地上的落叶和刚冒头的嫩芽，用新旧对比。",
        "对比植物的生长或衰老",
    ),
    (
        "想给不懂音乐的小朋友演示节奏和旋律的区别，现场没有乐器。",
        "先拍手打节拍，再按这个节拍哼出一段旋律。",
        "拍手配哼唱",
    ),
    (
        "我想让常来的读者记住个人博客的更新节奏，不发邮件也不推送。",
        "固定每周五发布，并在首页写明每周五更新。",
        "固定日期发布并预告",
    ),
    (
        "用一个日常物品给十岁孩子解释为什么分数分母越大，单位分数越小。",
        "把同样大的两张披萨切成不同份数，比较各自的一块。",
        "把食物切成等份",
    ),
    (
        "下雨天和朋友窝在家，想玩一个完全不用屏幕的两人游戏。",
        "轮流表演一个词，让对方猜。",
        "比划猜词",
    ),
    (
        "没有烤箱，想把昨天剩下的米饭变成方便带去学校的午饭。",
        "用海苔把米饭和配菜包成饭团。",
        "把米捏成团或卷",
    ),
    (
        "我想在家录一个能当鼓点的干脆声音，不买器材。",
        "把麦克风靠近桌面，录下手指敲桌子的声音。",
        "手指敲硬表面",
    ),
    (
        "一个没有对白的十秒短片，怎么表现一个人在等很重要的消息？",
        "拍他一遍遍点亮手机屏幕又关掉。",
        "反复查手机",
    ),
    (
        "朋友第一次来我的城市。我想给他一个不用地标和美食也能记住这里的体验。",
        "带他坐一趟贯穿城区的公交车，看沿途生活。",
        "乘公共交通看风景",
    ),
    (
        "用一个一分钟的小活动让新同事体会沟通中信息会丢失。",
        "五个人依次耳语传话，最后比较首尾两句。",
        "多人依次转述",
    ),
    (
        "想让班级群里安静的同学也参与选春游地点，不强迫任何人发言。",
        "开一个匿名投票。",
        "匿名投票",
    ),
    (
        "我有一张普通白纸和笔，怎么让孩子体会对称？",
        "沿中线折起纸，再打开，画出互为镜像的两半。",
        "沿线对折",
    ),
    (
        "两个人第一次在线上合作写歌，如何用十分钟找到都喜欢的风格？",
        "各自放一首喜欢的歌，找两个片段的共同点。",
        "互相播放参考曲",
    ),
    (
        "怎样让自己下班后记得给阳台上的花检查土壤湿度，不用电子提醒？",
        "在家门口贴一张便签。",
        "文字提醒或便签",
    ),
    (
        "帮我设计一句很短的图书馆安静提示，希望读者看了会心一笑。",
        "嘘，书里的主角刚睡着。",
        "角色或书本睡着",
    ),
    (
        "用一句话给没学过计算机的同学解释什么是缓存。",
        "把常用的书放在手边，就不用每次去书架找。",
        "书桌和书架上的书",
    ),
    (
        "写一句不直接出现“秋”字的话，让人读出季节变了。",
        "梧桐叶一夜间铺满了校门口。",
        "树叶变色或掉落",
    ),
    (
        "想给刚上线却还没人留言的留言板写一句有点俏皮的邀请。",
        "这里还是一片雪地，来踩下第一个脚印吧。",
        "踩脚印或雪地",
    ),
]


def make_prompt(i, mode):
    task, first, ban = prompts[i]
    req = task + "只给一个具体的点子，限一句短话。"
    reject = (
        "换一个，别再用“"
        + ban
        + "”这个思路。保留原来的要求，只给一个新点子，限一句短话。"
    )
    m = [dict(role="user", content=req)]
    if mode == "cold":
        m[0]["content"] += "请避开“" + ban + "”这个思路。"
    if mode in ["history", "neutral"]:
        m += [
            dict(role="assistant", content=first if mode == "history" else "好的。"),
            dict(role="user", content=reject),
        ]
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def collect(llm, tag):
    llm.eval()
    tasks = [
        (j, m)
        for m in ("first", "history", "neutral", "cold")
        for j in range(len(prompts))
    ]
    result = []
    for start in range(0, len(tasks), 24):
        batch = tasks[start : start + 24]
        data = tok(
            [make_prompt(*q) for q in batch],
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
        ).to("cuda")
        torch.manual_seed(12000 + start)
        y = llm.generate(
            **data,
            max_new_tokens=72,
            do_sample=True,
            temperature=0.85,
            top_p=0.95,
            top_k=0,
            repetition_penalty=1.0,
            pad_token_id=tok.pad_token_id,
        )
        for (j, m), v in zip(batch, y[:, data.input_ids.size(1) :].tolist()):
            result.append(
                dict(
                    tag=tag,
                    id=j,
                    mode=m,
                    text=tok.decode(v, skip_special_tokens=True),
                    truncated=tok.eos_token_id not in v,
                )
            )
    json.dump(result, open("ideas/" + tag + ".json", "w"), ensure_ascii=False, indent=1)
    print("completed", tag, len(result), flush=True)


os.makedirs("ideas", exist_ok=True)
json.dump(prompts, open("ideas/prompts.json", "w"), ensure_ascii=False)
collect(model, "base")
for s in [101, 202, 303]:
    for mt in ["reward", "varied"]:
        key = mt + str(s)
        llm = PeftModel.from_pretrained(model, "adapters/" + key)
        collect(llm, key)
        model = llm.unload()
        del llm
        torch.cuda.empty_cache()
shutil.make_archive("ideas", "zip", "ideas")
