from summa.summarizer import summarize

text2 = """
Social media has become an important part of everyday life, especially among teenagers and young adults.
Platforms such as Instagram, TikTok, and Snapchat allow people to communicate, share experiences, and stay connected with friends.
Many young people use social media every day to interact with others and discover new information.
Social media can have positive effects by helping users maintain friendships and find communities with similar interests.
For example, students who feel isolated may find support through online communities and social media groups.
Social media also provides opportunities for creativity, self-expression, and learning new skills.

However, researchers have raised concerns about the potential negative effects of excessive social media use on mental health.
Spending too much time on social media may contribute to stress, anxiety, and reduced sleep quality.
Some users experience pressure to compare their appearance, lifestyle, and achievements with those of others online.
This constant comparison can negatively affect self-esteem and create unrealistic expectations.
Another concern is cyberbullying, which can have serious emotional consequences for young people.
Social media algorithms may also encourage users to spend more time online by continuously recommending engaging content.

Experts suggest that developing healthy social media habits can help reduce these negative effects.
Setting screen time limits, taking regular breaks, and avoiding social media before bedtime may improve well-being.
Parents and educators can also help young people understand how social media platforms influence their behavior.
Overall, social media offers both benefits and risks, and its impact depends partly on how individuals use these platforms.
"""

print("SUMMARY (20%):")
print(summarize(text2, ratio=0.2))

print("\nSUMMARY (50%):")
print(summarize(text2, ratio=0.5))

print("\nSUMMARY (100 words):")
print(summarize(text2, words=100))