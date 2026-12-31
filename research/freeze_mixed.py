import json
from pathlib import Path
import bench as b
cases=[
 ("Вчера я зпаустил Docker и всё заработало.","Вчера я запустил Docker и всё заработало."),
 ("Давай проверим новый API.", "Давай проверим новый API."),
 ("Привет, hf,jnftn ли эта штука?","Привет, работает ли эта штука?"),
 ("Я отвтеил на твой вопрос.","Я ответил на твой вопрос."),
 ("I wnat to check the code, давай.","I want to check the code, давай."),
 ("Новая вресия работает с TypeScript.","Новая версия работает с TypeScript."),
 ("Сегодня провреил всё, проблем нет.","Сегодня проверил всё, проблем нет."),
 ("Ну я yt знаю точно.","Ну я не знаю точно."),
 ("ASMR, JSON, CSS, API, MCP — не трогай их.","ASMR, JSON, CSS, API, MCP — не трогай их."),
 ("Вот код: git reset --hard","Вот код: git reset --hard"),
 ("npm install zod","npm install zod"),
 ("Ссылка https://example.com/api/v1?q=abc","Ссылка https://example.com/api/v1?q=abc"),
 ("Запиши C:\\repo\\src\\index.ts без изменений.","Запиши C:\\repo\\src\\index.ts без изменений."),
 ("Имена TanStack, tRPC, Kysely, PGlite.","Имена TanStack, tRPC, Kysely, PGlite."),
 ("Бля, чё происходит, щас гляну.","Бля, чё происходит, щас гляну."),
 ("Хрен его знает, блять, что это за фигня.","Хрен его знает, блять, что это за фигня."),
 ("We use env vars and npm scripts.","We use env vars and npm scripts."),
 ("I need to see the JSON response.","I need to see the JSON response."),
 ("Нужен небольшой fix, а не новый feature.","Нужен небольшой fix, а не новый feature."),
 ("  Я хчоу   сохранить отступы.\n\nНичего не меняй.  ","  Я хочу   сохранить отступы.\n\nНичего не меняй.  "),
 ("Купил новый монитор!!! Всё супер.","Купил новый монитор!!! Всё супер."),
 ("Не меняй isLoading и useEffect.","Не меняй isLoading и useEffect."),
 ("Напиши: git checkout main. И всё.","Напиши: git checkout main. И всё."),
 ("Зачем ты пеефразируешь моё сообщение?","Зачем ты перефразируешь моё сообщение?"),
 ("я щас проврею; подожди","я щас проверю; подожди"),
 ("I need to udpate the config.","I need to update the config."),
 ("Just leave the orignal message.","Just leave the original message."),
 ("Посмотри, rfr это рабоатет.","Посмотри, как это работает."),
 ("Выведи в консоль: console.log('hello')","Выведи в консоль: console.log('hello')"),
 ("Не надо переводить слово hello.","Не надо переводить слово hello."),
 ("Реши проблему с нсцдщ.","Реши проблему с нсцдщ."),
 ("Ничего не меняй: pnpm, Bun, Hono, Zod.","Ничего не меняй: pnpm, Bun, Hono, Zod."),
 ("BERT может ранжировтаь варианты.","BERT может ранжировать варианты."),
 ("Я не хчоу менять пунктуацию, понятно?","Я не хочу менять пунктуацию, понятно?"),
 ("Проверь, пожалуйста, одну ошибку.\n    И сохрани форматирование.","Проверь, пожалуйста, одну ошибку.\n    И сохрани форматирование."),
 ("No worries, я всё понимаю.","No worries, я всё понимаю."),
 ("Возможно, yt hf,jnftn только одна кнопка.","Возможно, не работает только одна кнопка."),
]
for gold,word,swap in [
 ("Давай переберем эту настройку.","переберем",False),
 ("Чуть позже напишу сообщение.","напишу",False),
 ("Давай попробуем ещё раз.","попробуем",True),
 ("Сейчас хочу проверить новый API.","проверить",False),
 ("Please check settings before launch.","settings",False),
 ("Я не понимаю, где пропала кнопка.","понимаю",True),
 ("Слушай, этот проект уже работает.","проект",True)]:
 bad=b.flip(word)
 if swap: bad=bad[:1]+bad[2]+bad[1]+bad[3:]
 cases.append((gold.replace(word,bad,1),gold))
p=Path(__file__).parent/'v2/mixed_challenge.json';p.write_text(json.dumps(cases,ensure_ascii=False,indent=2))
print('Mixed frozen',len(cases),'clean',sum(a==c for a,c in cases))
