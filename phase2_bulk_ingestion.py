import time
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
BATCH_SIZE = 64
MODEL_NAME = "BAAI/bge-base-en-v1.5"
COLLECTION_NAME = "media_catalog"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Executing pipeline on device: {device.upper()}")

model = SentenceTransformer(MODEL_NAME, device=device)
client = QdrantClient(path="./local_qdrant_db")

# ==========================================
# 2. REAL MOVIES & TV SHOWS DATASET
# ==========================================
media_catalog = [
    # ── Original Phase 1 entries (now with full schema) ──
    {"id": 1, "title": "Inception", "type": "Movie", "genre": "Sci-Fi", "release_year": 2010, "popularity": 8.4,
     "overview": "A skilled thief who steals corporate secrets through dream-sharing technology is given the inverse task of planting an idea into a CEO's mind. A mind-bending heist through layered subconscious realities where nothing is as it seems."},
    {"id": 2, "title": "Interstellar", "type": "Movie", "genre": "Sci-Fi", "release_year": 2014, "popularity": 8.7,
     "overview": "A team of explorers travel through a wormhole near Saturn in an attempt to find a new habitable planet for humanity. An emotional epic about love, sacrifice, and the mysteries of space-time, black holes, and gravitational anomalies."},
    {"id": 3, "title": "The Conjuring", "type": "Movie", "genre": "Horror", "release_year": 2013, "popularity": 7.5,
     "overview": "Paranormal investigators Ed and Lorraine Warren work to help a family terrorized by a dark presence in their secluded farmhouse. Classic haunted house horror with terrifying jumpscares, demonic entities, and exorcism rituals."},
    {"id": 4, "title": "Ted Lasso", "type": "TV Show", "genre": "Comedy", "release_year": 2020, "popularity": 8.8,
     "overview": "An American college football coach is hired to manage a struggling English Premier League soccer team despite having no experience. An incredibly wholesome, feel-good comedy drama about kindness, sportsmanship, and believing in people."},

    # ── Classic & Acclaimed Movies ──
    {"id": 5, "title": "The Shawshank Redemption", "type": "Movie", "genre": "Drama", "release_year": 1994, "popularity": 9.3,
     "overview": "A banker sentenced to life in Shawshank State Penitentiary for the murder of his wife and her lover maintains his innocence and finds solace through acts of common decency. A powerful story of hope, friendship, resilience, and the human spirit's refusal to be broken."},
    {"id": 6, "title": "The Godfather", "type": "Movie", "genre": "Crime", "release_year": 1972, "popularity": 9.2,
     "overview": "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant youngest son. An epic tale of family loyalty, power, corruption, and the moral compromises that come with the American Dream."},
    {"id": 7, "title": "Pulp Fiction", "type": "Movie", "genre": "Crime", "release_year": 1994, "popularity": 8.9,
     "overview": "The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption. A darkly comedic and non-linear masterpiece of witty dialogue and unexpected twists."},
    {"id": 8, "title": "Fight Club", "type": "Movie", "genre": "Drama", "release_year": 1999, "popularity": 8.8,
     "overview": "An insomniac office worker and a devil-may-care soap maker form an underground fight club that evolves into an anarchist movement against consumer culture. A visceral exploration of masculinity, identity crisis, and anti-establishment rebellion."},
    {"id": 9, "title": "The Matrix", "type": "Movie", "genre": "Sci-Fi", "release_year": 1999, "popularity": 8.7,
     "overview": "A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers. A groundbreaking cyberpunk action film exploring simulated reality, artificial intelligence, and the nature of human consciousness."},
    {"id": 10, "title": "Forrest Gump", "type": "Movie", "genre": "Drama", "release_year": 1994, "popularity": 8.8,
     "overview": "The story of a simple man with a low IQ who unwittingly influences several historical events in the 20th century United States. A heartwarming tale of innocence, love, destiny, and the extraordinary journey of an ordinary man through American history."},
    {"id": 11, "title": "The Dark Knight", "type": "Movie", "genre": "Action", "release_year": 2008, "popularity": 9.0,
     "overview": "When the menacing Joker emerges as Gotham's newest criminal mastermind, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice. A dark and gripping crime thriller exploring heroism, chaos, and moral boundaries."},
    {"id": 12, "title": "Gladiator", "type": "Movie", "genre": "Action", "release_year": 2000, "popularity": 8.5,
     "overview": "A former Roman General sets out to exact vengeance against the corrupt emperor who murdered his family and sent him into slavery. An epic tale of revenge, honor, and redemption set in the brutal arena of the Roman Colosseum."},
    {"id": 13, "title": "Titanic", "type": "Movie", "genre": "Romance", "release_year": 1997, "popularity": 7.9,
     "overview": "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious ill-fated R.M.S. Titanic. A sweeping romantic epic of forbidden love, class divide, and tragic sacrifice against the backdrop of the most famous maritime disaster."},
    {"id": 14, "title": "Jurassic Park", "type": "Movie", "genre": "Adventure", "release_year": 1993, "popularity": 8.2,
     "overview": "A wealthy entrepreneur secretly creates a theme park featuring living dinosaurs drawn from prehistoric DNA. When the park's security system fails, the visitors must survive among predatory creatures in a terrifying fight for survival."},
    {"id": 15, "title": "The Silence of the Lambs", "type": "Movie", "genre": "Thriller", "release_year": 1991, "popularity": 8.6,
     "overview": "A young FBI cadet must receive the help of an incarcerated and manipulative cannibal killer to help catch another serial killer who skins his victims. A chilling psychological thriller of cat-and-mouse mind games between predator and prey."},
    {"id": 16, "title": "Schindler's List", "type": "Movie", "genre": "Drama", "release_year": 1993, "popularity": 9.0,
     "overview": "In German-occupied Poland during World War II, industrialist Oskar Schindler gradually becomes concerned for his Jewish workforce after witnessing their persecution by the Nazis. A devastating and deeply moving historical epic about courage and humanity in the darkest of times."},
    {"id": 17, "title": "Goodfellas", "type": "Movie", "genre": "Crime", "release_year": 1990, "popularity": 8.7,
     "overview": "The story of Henry Hill and his life in the mob, covering his relationship with his wife Karen and his mob partners. A riveting rise-and-fall gangster saga filled with betrayal, paranoia, and the intoxicating allure of the criminal underworld."},

    # ── Animation & Family ──
    {"id": 18, "title": "The Lion King", "type": "Movie", "genre": "Animation", "release_year": 1994, "popularity": 8.5,
     "overview": "A young lion prince flees his kingdom only to learn the true meaning of responsibility and bravery after the murder of his father by his treacherous uncle. An emotionally powerful coming-of-age story about family, loss, identity, and the circle of life."},
    {"id": 19, "title": "Toy Story", "type": "Movie", "genre": "Animation", "release_year": 1995, "popularity": 8.3,
     "overview": "A cowboy doll is profoundly threatened and jealous when a new spaceman action figure supplants him as top toy in a boy's room. A groundbreaking animated film about friendship, jealousy, belonging, and what it means to be loved."},
    {"id": 20, "title": "Finding Nemo", "type": "Movie", "genre": "Animation", "release_year": 2003, "popularity": 8.2,
     "overview": "After his son is captured in the Great Barrier Reef and taken to Sydney, a timid clownfish sets out on a journey to bring him home. An underwater adventure about parental love, overcoming fear, and the courage to let go."},
    {"id": 21, "title": "WALL-E", "type": "Movie", "genre": "Animation", "release_year": 2008, "popularity": 8.4,
     "overview": "In the distant future, a small waste-collecting robot inadvertently embarks on a space journey that will ultimately decide the fate of mankind. A beautiful and poignant love story wrapped in environmental commentary about loneliness, connection, and hope."},
    {"id": 22, "title": "Up", "type": "Movie", "genre": "Animation", "release_year": 2009, "popularity": 8.3,
     "overview": "An elderly widower ties thousands of balloons to his house and flies to South America to fulfill a promise to his late wife. A deeply emotional adventure about grief, letting go, finding new purpose, and the unexpected friendships that heal us."},
    {"id": 23, "title": "Inside Out", "type": "Movie", "genre": "Animation", "release_year": 2015, "popularity": 8.1,
     "overview": "After young Riley is uprooted from her Midwest life and moved to San Francisco, her emotions — Joy, Fear, Anger, Disgust and Sadness — conflict on how best to navigate a new city. A brilliant exploration of emotional intelligence, growing up, and the importance of sadness."},
    {"id": 24, "title": "Coco", "type": "Movie", "genre": "Animation", "release_year": 2017, "popularity": 8.4,
     "overview": "Aspiring musician Miguel enters the stunning and colorful Land of the Dead to find his great-great-grandfather and uncover the truth behind his family's generations-old ban on music. A vibrant celebration of Mexican culture, family bonds, memory, and the enduring power of music."},
    {"id": 25, "title": "Spider-Man: Into the Spider-Verse", "type": "Movie", "genre": "Animation", "release_year": 2018, "popularity": 8.4,
     "overview": "Teen Miles Morales becomes the Spider-Man of his reality and crosses paths with five counterparts from other dimensions to stop a threat to all realities. A visually revolutionary, emotionally resonant superhero origin story about identity, belonging, and taking a leap of faith."},

    # ── Modern Thriller & Horror ──
    {"id": 26, "title": "Parasite", "type": "Movie", "genre": "Thriller", "release_year": 2019, "popularity": 8.5,
     "overview": "Greed and class discrimination threaten the newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan. A masterful dark comedy thriller about wealth inequality, social parasitism, and the violence lurking beneath polished surfaces."},
    {"id": 27, "title": "Get Out", "type": "Movie", "genre": "Horror", "release_year": 2017, "popularity": 7.7,
     "overview": "A young African-American visits his white girlfriend's parents for the weekend, where his simmering uneasiness about their reception of him eventually reaches a boiling point. A razor-sharp social horror satire about racism, exploitation, and the terror of being an outsider."},
    {"id": 28, "title": "A Quiet Place", "type": "Movie", "genre": "Horror", "release_year": 2018, "popularity": 7.5,
     "overview": "A family is forced to live in silence while hiding from creatures that hunt by sound. A tense and deeply emotional survival horror about parenthood, sacrifice, and the lengths we go to protect those we love in a world where a single sound means death."},
    {"id": 29, "title": "Hereditary", "type": "Movie", "genre": "Horror", "release_year": 2018, "popularity": 7.3,
     "overview": "A grieving family is haunted by tragic and disturbing occurrences after the death of their secretive grandmother. A deeply unsettling psychological horror about inherited trauma, grief spiraling into madness, and demonic forces lurking within family lineage."},
    {"id": 30, "title": "Midsommar", "type": "Movie", "genre": "Horror", "release_year": 2019, "popularity": 7.1,
     "overview": "A couple travels to Northern Europe to visit a rural hometown's fabled Swedish mid-summer festival, but what begins as an idyllic retreat quickly devolves into an increasingly violent and bizarre competition. A daylight folk horror about toxic relationships, cults, and grief rituals."},
    {"id": 31, "title": "The Witch", "type": "Movie", "genre": "Horror", "release_year": 2015, "popularity": 6.9,
     "overview": "A devout Puritan family in 1630s New England is torn apart by the forces of witchcraft, black magic, and demonic possession. A slow-burning atmospheric period horror that explores religious hysteria, isolation, female oppression, and the seductive power of the forbidden."},
    {"id": 32, "title": "It Follows", "type": "Movie", "genre": "Horror", "release_year": 2014, "popularity": 6.8,
     "overview": "A young woman is followed by an unknown supernatural force after a sexual encounter. A uniquely terrifying and atmospheric horror film about dread, paranoia, and an inescapable curse that walks slowly but never stops pursuing you."},

    # ── Modern Action & Adventure ──
    {"id": 33, "title": "John Wick", "type": "Movie", "genre": "Action", "release_year": 2014, "popularity": 7.4,
     "overview": "An ex-hitman comes out of retirement to track down the gangsters that killed his dog and took everything from him. A stylish and brutally choreographed revenge thriller with breathtaking gun-fu action sequences and an underworld of assassins."},
    {"id": 34, "title": "Mad Max: Fury Road", "type": "Movie", "genre": "Action", "release_year": 2015, "popularity": 8.1,
     "overview": "In a post-apocalyptic wasteland, a woman rebels against a tyrannical ruler in search of her homeland with the aid of a group of female prisoners and a drifter named Max. A relentless, adrenaline-fueled chase through the desert about liberation and survival."},
    {"id": 35, "title": "Edge of Tomorrow", "type": "Movie", "genre": "Sci-Fi", "release_year": 2014, "popularity": 7.9,
     "overview": "A soldier fighting aliens gets caught in a time loop, reliving the same brutal day of combat over and over while becoming a better warrior with each reset. A thrilling sci-fi action film blending Groundhog Day repetition with intense alien warfare."},
    {"id": 36, "title": "Avengers: Endgame", "type": "Movie", "genre": "Action", "release_year": 2019, "popularity": 8.4,
     "overview": "After the devastating events of Infinity War, the remaining Avengers assemble once more to reverse Thanos's actions and restore balance to the universe. An epic culmination of a decade of superhero storytelling about sacrifice, time travel, and the power of unity."},
    {"id": 37, "title": "Django Unchained", "type": "Movie", "genre": "Action", "release_year": 2012, "popularity": 8.4,
     "overview": "With the help of a German bounty-hunter, a freed slave sets out to rescue his wife from a brutal Mississippi plantation owner. A bold and bloody revenge western blending dark humor, stylized violence, and unflinching commentary on American slavery."},

    # ── Sci-Fi & Speculative ──
    {"id": 38, "title": "Blade Runner 2049", "type": "Movie", "genre": "Sci-Fi", "release_year": 2017, "popularity": 8.0,
     "overview": "A young blade runner's discovery of a long-buried secret leads him to track down former blade runner Rick Deckard, who has been missing for thirty years. A visually stunning neo-noir exploring what it means to be human, memory, and identity in a dystopian future."},
    {"id": 39, "title": "Arrival", "type": "Movie", "genre": "Sci-Fi", "release_year": 2016, "popularity": 7.9,
     "overview": "A linguist is recruited by the military to communicate with alien lifeforms after twelve mysterious spacecraft appear around the world. A cerebral and emotionally devastating sci-fi film about language, time, grief, and the choices that define our existence."},
    {"id": 40, "title": "Dune", "type": "Movie", "genre": "Sci-Fi", "release_year": 2021, "popularity": 8.0,
     "overview": "A brilliant and gifted young man born into a great destiny beyond his understanding must travel to the most dangerous planet in the universe to ensure the future of his family and his people. An epic space opera about power, religion, ecology, and messianic prophecy on a desert world."},
    {"id": 41, "title": "Ex Machina", "type": "Movie", "genre": "Sci-Fi", "release_year": 2014, "popularity": 7.7,
     "overview": "A young programmer is selected to participate in a groundbreaking experiment in synthetic intelligence by evaluating the human qualities of a highly advanced humanoid AI. A tense and cerebral thriller about consciousness, manipulation, and the dangerous hubris of playing God."},
    {"id": 42, "title": "Her", "type": "Movie", "genre": "Sci-Fi", "release_year": 2013, "popularity": 8.0,
     "overview": "A lonely writer develops an unlikely relationship with an operating system designed to meet his every need. A tender and melancholic exploration of love, loneliness, human connection, and what happens when technology becomes more emotionally available than people."},
    {"id": 43, "title": "The Martian", "type": "Movie", "genre": "Sci-Fi", "release_year": 2015, "popularity": 8.0,
     "overview": "An astronaut becomes stranded on Mars after his team assumes him dead and must rely on his ingenuity to find a way to signal home. A gripping and uplifting survival story about science, human determination, and the will to live against impossible odds."},
    {"id": 44, "title": "Gravity", "type": "Movie", "genre": "Sci-Fi", "release_year": 2013, "popularity": 7.7,
     "overview": "Two astronauts are stranded in space after the mid-orbit destruction of their space shuttle and must find a way back to Earth. A visually breathtaking and intensely claustrophobic survival thriller about isolation, rebirth, and the terrifying vastness of outer space."},
    {"id": 45, "title": "Ready Player One", "type": "Movie", "genre": "Sci-Fi", "release_year": 2018, "popularity": 7.4,
     "overview": "When the creator of a virtual reality world dies, he releases a video challenging players to find his Easter Egg which will give the finder his fortune. A nostalgic adventure through pop culture and gaming worlds about escapism, identity, and reality vs. virtual life."},

    # ── Psychological Drama & Mystery ──
    {"id": 46, "title": "The Social Network", "type": "Movie", "genre": "Drama", "release_year": 2010, "popularity": 7.8,
     "overview": "The story of the founding of Facebook and the resulting lawsuits that followed. A razor-sharp drama about genius, ambition, betrayal, and the loneliness that comes from building the world's most connected platform while destroying every real relationship."},
    {"id": 47, "title": "Whiplash", "type": "Movie", "genre": "Drama", "release_year": 2014, "popularity": 8.5,
     "overview": "A promising young drummer enrolls at a cut-throat music conservatory where his dreams of greatness are mentored by an instructor who will stop at nothing to realize a student's potential. An electrifying exploration of obsession, abuse, artistic perfection, and the cost of greatness."},
    {"id": 48, "title": "La La Land", "type": "Movie", "genre": "Romance", "release_year": 2016, "popularity": 8.0,
     "overview": "A jazz pianist and an aspiring actress fall in love while pursuing their dreams in Los Angeles. A dazzling modern musical about the bittersweet tension between romantic love and individual ambition, set against the dreamy backdrop of Hollywood."},
    {"id": 49, "title": "Everything Everywhere All at Once", "type": "Movie", "genre": "Sci-Fi", "release_year": 2022, "popularity": 8.0,
     "overview": "An aging Chinese immigrant is swept up in an insane adventure where she alone can save the world by exploring other universes connecting with the lives she could have led. A wildly inventive multiverse film about family, existential nihilism, immigrant experience, and unconditional love."},
    {"id": 50, "title": "The Truman Show", "type": "Movie", "genre": "Drama", "release_year": 1998, "popularity": 8.2,
     "overview": "An insurance salesman discovers his whole life is actually a reality TV show and everyone around him are actors. A brilliant satirical commentary on surveillance, media manipulation, free will, and the courage to break free from the comfortable prison of an artificial reality."},
    {"id": 51, "title": "Eternal Sunshine of the Spotless Mind", "type": "Movie", "genre": "Romance", "release_year": 2004, "popularity": 8.3,
     "overview": "When their relationship turns sour, a couple undergoes a medical procedure to have each other erased from their memories. A heartbreakingly beautiful exploration of love, loss, memory, and whether we are doomed to repeat our mistakes or choose love despite knowing the pain."},
    {"id": 52, "title": "The Prestige", "type": "Movie", "genre": "Thriller", "release_year": 2006, "popularity": 8.5,
     "overview": "Two rival magicians in Victorian London engage in a bitter battle of wits and deception, each trying to create the ultimate illusion while sacrificing everything. A twisting psychological thriller about obsession, sacrifice, and the dark lengths men go to in pursuit of greatness."},
    {"id": 53, "title": "Memento", "type": "Movie", "genre": "Thriller", "release_year": 2000, "popularity": 8.4,
     "overview": "A man with short-term memory loss attempts to track down his wife's killer using notes, photographs, and tattoos on his body. A mind-bending reverse-chronological thriller about truth, self-deception, and the unreliability of human memory."},
    {"id": 54, "title": "12 Angry Men", "type": "Movie", "genre": "Drama", "release_year": 1957, "popularity": 9.0,
     "overview": "A jury holdout attempts to prevent a miscarriage of justice by forcing his colleagues to reconsider the evidence in a murder trial. A masterclass in tension, persuasion, and moral courage — proving that one person's conviction can change everything."},
    {"id": 55, "title": "The Departed", "type": "Movie", "genre": "Crime", "release_year": 2006, "popularity": 8.5,
     "overview": "An undercover cop and a mole in the police force attempt to identify each other while infiltrating an Irish gang in South Boston. A gripping crime thriller of dual identities, paranoia, loyalty, and the devastating consequences of living a double life."},
    {"id": 56, "title": "No Country for Old Men", "type": "Movie", "genre": "Thriller", "release_year": 2007, "popularity": 8.2,
     "overview": "Violence and mayhem ensue after a hunter stumbles upon a drug deal gone wrong and a suitcase full of cash in the Texas desert. A haunting meditation on fate, mortality, and the unstoppable nature of evil, anchored by one of cinema's most terrifying villains."},
    {"id": 57, "title": "The Grand Budapest Hotel", "type": "Movie", "genre": "Comedy", "release_year": 2014, "popularity": 8.1,
     "overview": "A writer encounters the owner of an aging high-class hotel, who tells him of his early years serving as a lobby boy under the hotel's legendary concierge. A whimsical and visually stunning comedy about friendship, nostalgia, and the fading elegance of a bygone European era."},
    {"id": 58, "title": "Knives Out", "type": "Movie", "genre": "Mystery", "release_year": 2019, "popularity": 7.9,
     "overview": "A detective investigates the death of a patriarch of an eccentric, combative family. A delightfully clever whodunit mystery that peels back layers of family secrets, wealth, entitlement, and immigrant identity with sharp wit and satisfying twists."},
    {"id": 59, "title": "Joker", "type": "Movie", "genre": "Drama", "release_year": 2019, "popularity": 8.4,
     "overview": "A mentally troubled comedian in Gotham City is disregarded and mistreated by society, leading him down a path of revolution and bloody crime. A dark character study about mental illness, societal neglect, and the transformation from broken victim to chaotic villain."},
    {"id": 60, "title": "Black Swan", "type": "Movie", "genre": "Thriller", "release_year": 2010, "popularity": 8.0,
     "overview": "A committed dancer struggles to maintain her sanity after winning the lead role in a production of Swan Lake. A psychosexual thriller about perfectionism, artistic obsession, identity fracture, and the self-destruction that comes from pursuing absolute perfection."},
    {"id": 61, "title": "10 Cloverfield Lane", "type": "Movie", "genre": "Thriller", "release_year": 2016, "popularity": 7.2,
     "overview": "A young woman wakes up in an underground bunker after a car accident, told by her captor that the outside world is contaminated. A claustrophobic psychological thriller about survival, paranoia, and the terrifying uncertainty of not knowing what's real."},
    {"id": 62, "title": "There Will Be Blood", "type": "Movie", "genre": "Drama", "release_year": 2007, "popularity": 8.2,
     "overview": "A ruthless silver miner turned oilman moves to oil-rich California at the turn of the century, where his greed and ambition consume everything. An epic portrait of American capitalism, religious hypocrisy, and the monstrous isolation of unchecked ambition."},

    # ── TV Shows ──
    {"id": 63, "title": "Breaking Bad", "type": "TV Show", "genre": "Crime", "release_year": 2008, "popularity": 9.5,
     "overview": "A high school chemistry teacher diagnosed with terminal lung cancer partners with a former student to manufacture and sell crystal meth to secure his family's future. A gripping transformation from mild-mannered teacher to ruthless drug kingpin exploring morality, pride, and consequence."},
    {"id": 64, "title": "Stranger Things", "type": "TV Show", "genre": "Sci-Fi", "release_year": 2016, "popularity": 8.7,
     "overview": "When a young boy vanishes, a small town uncovers a mystery involving secret government experiments, terrifying supernatural forces, and one strange little girl with psychic powers. A nostalgic 80s-inspired sci-fi horror adventure about friendship, courage, and the Upside Down."},
    {"id": 65, "title": "Game of Thrones", "type": "TV Show", "genre": "Fantasy", "release_year": 2011, "popularity": 9.3,
     "overview": "Nine noble families fight for control over the lands of Westeros, while an ancient enemy returns after being dormant for millennia. An epic fantasy saga of political intrigue, war, betrayal, dragons, and the ruthless pursuit of power in a medieval world where winter is coming."},
    {"id": 66, "title": "The Office", "type": "TV Show", "genre": "Comedy", "release_year": 2005, "popularity": 9.0,
     "overview": "A mockumentary on a group of typical office workers at a paper company in Scranton, Pennsylvania, where the weights of everyday mundane work life are explored. A hilarious and heartwarming workplace comedy about friendship, romance, and finding meaning in the most boring job imaginable."},
    {"id": 67, "title": "Friends", "type": "TV Show", "genre": "Comedy", "release_year": 1994, "popularity": 8.9,
     "overview": "Six friends navigate the ups and downs of life, love, and careers while living together in Manhattan. A beloved sitcom about the unbreakable bonds of friendship, romantic mishaps, and the hilarious chaos of young adult life in New York City."},
    {"id": 68, "title": "Black Mirror", "type": "TV Show", "genre": "Sci-Fi", "release_year": 2011, "popularity": 8.8,
     "overview": "An anthology series exploring a twisted, high-tech multiverse where humanity's greatest innovations and darkest instincts collide. Each standalone episode is a dark cautionary tale about technology, social media, surveillance, and the terrifying future we're building for ourselves."},
    {"id": 69, "title": "The Mandalorian", "type": "TV Show", "genre": "Sci-Fi", "release_year": 2019, "popularity": 8.7,
     "overview": "A lone bounty hunter in the outer reaches of the galaxy finds himself protecting a mysterious alien child from Imperial remnants. A thrilling space western set in the Star Wars universe about fatherhood, honor, and the way of the warrior."},
    {"id": 70, "title": "Wednesday", "type": "TV Show", "genre": "Mystery", "release_year": 2022, "popularity": 8.1,
     "overview": "Wednesday Addams is sent to Nevermore Academy, a school for outcasts, where she attempts to master her psychic ability and solve a supernatural murder mystery. A darkly comedic coming-of-age mystery blending gothic horror aesthetics with teenage angst and detective intrigue."},
    {"id": 71, "title": "Squid Game", "type": "TV Show", "genre": "Thriller", "release_year": 2021, "popularity": 8.0,
     "overview": "Hundreds of cash-strapped contestants accept a strange invitation to compete in deadly children's games for a tempting prize. A brutal and allegorical survival thriller about desperation, inequality, human nature, and the monstrous entertainment of watching others suffer."},
    {"id": 72, "title": "Money Heist", "type": "TV Show", "genre": "Crime", "release_year": 2017, "popularity": 8.2,
     "overview": "A criminal mastermind who goes by 'The Professor' recruits a group of misfits to carry out the biggest heist in recorded history — printing billions of euros inside the Royal Mint of Spain. A pulse-pounding heist thriller about resistance, love, and outsmarting the establishment."},
    {"id": 73, "title": "Dark", "type": "TV Show", "genre": "Sci-Fi", "release_year": 2017, "popularity": 8.8,
     "overview": "A missing child sets four families on a frantic hunt for answers as they unearth a mind-bending mystery that spans three generations in a small German town. A complex and cerebral time-travel thriller exploring fate, free will, and the inescapable loops of cause and effect."},
    {"id": 74, "title": "The Witcher", "type": "TV Show", "genre": "Fantasy", "release_year": 2019, "popularity": 8.2,
     "overview": "A mutated monster hunter for hire struggles to find his place in a world where people often prove more wicked than beasts. A dark fantasy adventure filled with magic, political machinations, and intertwined destinies across a war-torn medieval continent."},
    {"id": 75, "title": "Peaky Blinders", "type": "TV Show", "genre": "Crime", "release_year": 2013, "popularity": 8.8,
     "overview": "A gangster family epic set in 1920s Birmingham, England, centered on a gang who sew razor blades in the peaks of their caps. A stylish and atmospheric crime drama about ambition, trauma, family loyalty, and the ruthless rise to power in post-WWI Britain."},
    {"id": 76, "title": "Fleabag", "type": "TV Show", "genre": "Comedy", "release_year": 2016, "popularity": 8.7,
     "overview": "A dry-witted young woman navigates life, love, and loss in London while breaking the fourth wall to confide in the audience. A brilliantly written tragicomedy about grief, desire, self-destruction, and the messy complexity of being a modern woman."},
    {"id": 77, "title": "The Bear", "type": "TV Show", "genre": "Drama", "release_year": 2022, "popularity": 8.6,
     "overview": "A young chef from the fine dining world returns to Chicago to run his family's Italian beef sandwich shop after a tragedy. An intense and deeply human drama about grief, family, perfectionism, and the chaotic beauty of running a kitchen under extreme pressure."},
    {"id": 78, "title": "Severance", "type": "TV Show", "genre": "Sci-Fi", "release_year": 2022, "popularity": 8.7,
     "overview": "Employees at a mysterious biotech company undergo a surgical procedure that separates their work memories from their personal memories. A brilliantly unsettling sci-fi thriller about corporate control, identity, free will, and the terrifying implications of splitting your consciousness in two."},
    {"id": 79, "title": "Succession", "type": "TV Show", "genre": "Drama", "release_year": 2018, "popularity": 8.8,
     "overview": "The Roy family controls one of the biggest media and entertainment conglomerates in the world, and the aging patriarch's children fight for control of the empire. A viciously witty drama about wealth, power, toxic family dynamics, and the corrupting influence of inherited privilege."},
    {"id": 80, "title": "The Boys", "type": "TV Show", "genre": "Action", "release_year": 2019, "popularity": 8.7,
     "overview": "A group of vigilantes sets out to take down corrupt superheroes who abuse their superpowers for selfish gain. A darkly satirical and ultraviolent deconstruction of superhero culture, corporate greed, celebrity worship, and the dangerous myth of unchecked power."},
    {"id": 81, "title": "Arcane", "type": "TV Show", "genre": "Animation", "release_year": 2021, "popularity": 9.0,
     "overview": "Set in the utopian Piltover and the oppressed underground of Zaun, the story follows the origins of two iconic champions and the power that will tear them apart. A visually breathtaking animated series about sisterhood, class warfare, revolution, and the devastating cost of progress."},
    {"id": 82, "title": "Attack on Titan", "type": "TV Show", "genre": "Animation", "release_year": 2013, "popularity": 9.1,
     "overview": "Humanity lives inside cities surrounded by enormous walls due to the Titans, gigantic humanoid beings who devour humans. A dark and epic anime about freedom, war, moral ambiguity, and the horrifying truths hidden behind walls both literal and figurative."},
    {"id": 83, "title": "Narcos", "type": "TV Show", "genre": "Crime", "release_year": 2015, "popularity": 8.8,
     "overview": "A chronicled look at the criminal exploits of Colombian drug lord Pablo Escobar and the DEA agents pursuing him. A gripping true-crime drama about the rise and fall of the world's most powerful drug cartel, corruption, and the war on drugs."},
    {"id": 84, "title": "Chernobyl", "type": "TV Show", "genre": "Drama", "release_year": 2019, "popularity": 9.4,
     "overview": "A dramatization of the nuclear disaster that occurred in Ukraine in April 1986 and the unprecedented cleanup and cover-up that followed. A harrowing and devastating limited series about institutional lies, human sacrifice, and the catastrophic price of suppressing inconvenient truths."},
    {"id": 85, "title": "Band of Brothers", "type": "TV Show", "genre": "Drama", "release_year": 2001, "popularity": 9.4,
     "overview": "The story of Easy Company of the US Army 101st Airborne Division and their mission in World War II Europe, from Operation Overlord to V-J Day. A powerful and deeply moving war epic about brotherhood, courage, sacrifice, and the unbreakable bonds forged in combat."},
    {"id": 86, "title": "The Haunting of Hill House", "type": "TV Show", "genre": "Horror", "release_year": 2018, "popularity": 8.6,
     "overview": "A family is torn apart by paranormal experiences in the haunted Hill House, forcing them to confront the ghosts of their past. A masterfully crafted horror drama interweaving supernatural terror with deep emotional storytelling about grief, trauma, and familial dysfunction."},
    {"id": 87, "title": "The Last of Us", "type": "TV Show", "genre": "Drama", "release_year": 2023, "popularity": 8.8,
     "overview": "A hardened survivor is hired to smuggle a 14-year-old girl out of an oppressive quarantine zone across a post-apocalyptic United States ravaged by a fungal plague. An emotionally devastating journey about loss, love, and the moral compromises of survival in a broken world."},
    {"id": 88, "title": "True Detective", "type": "TV Show", "genre": "Crime", "release_year": 2014, "popularity": 9.0,
     "overview": "Two detectives investigate a series of ritualistic murders spanning decades across the Louisiana bayou. A dark and philosophically rich crime thriller exploring nihilism, obsession, masculinity, and the abyss that stares back when you investigate the darkest corners of human evil."},
    {"id": 89, "title": "Mindhunter", "type": "TV Show", "genre": "Crime", "release_year": 2017, "popularity": 8.6,
     "overview": "FBI agents Holden Ford and Bill Tench pioneer the development of criminal profiling by interviewing imprisoned serial killers. A chilling psychological crime drama about the birth of behavioral science, the nature of evil, and the toll of staring into the minds of monsters."},
    {"id": 90, "title": "Ozark", "type": "TV Show", "genre": "Crime", "release_year": 2017, "popularity": 8.5,
     "overview": "A financial adviser is forced to relocate his family to the Ozarks after a money laundering scheme goes wrong, plunging them into the criminal underworld. A tense and morally complex crime drama about desperation, family survival, and the quicksand of criminal entanglement."},
    {"id": 91, "title": "The Crown", "type": "TV Show", "genre": "Drama", "release_year": 2016, "popularity": 8.7,
     "overview": "The reign of Queen Elizabeth II from the 1940s to modern times, exploring the personal and political events that shaped the second half of the twentieth century. A lavish historical drama about duty, sacrifice, the weight of the crown, and the private struggles behind the palace walls."},

    # ── More Great Movies ──
    {"id": 92, "title": "The Shining", "type": "Movie", "genre": "Horror", "release_year": 1980, "popularity": 8.4,
     "overview": "A family heads to an isolated hotel for the winter where a sinister presence influences the father into violence, while his psychic son sees horrific forebodings. A masterwork of psychological horror about isolation, madness, and the ghosts that haunt us from within."},
    {"id": 93, "title": "Alien", "type": "Movie", "genre": "Horror", "release_year": 1979, "popularity": 8.5,
     "overview": "The crew of a commercial spacecraft encounter a deadly lifeform after investigating a mysterious transmission from an uninhabited planetoid. A claustrophobic sci-fi horror masterpiece about survival, corporate greed, and the terror of being hunted by a perfect predator in the void of space."},
    {"id": 94, "title": "The Terminator", "type": "Movie", "genre": "Sci-Fi", "release_year": 1984, "popularity": 8.1,
     "overview": "A cyborg assassin is sent back in time from a post-apocalyptic future to kill the mother of the future resistance leader. A relentless sci-fi thriller about time travel, artificial intelligence uprising, and the desperate fight to prevent the extinction of humanity."},
    {"id": 95, "title": "Back to the Future", "type": "Movie", "genre": "Sci-Fi", "release_year": 1985, "popularity": 8.5,
     "overview": "A teenager is accidentally sent back in time in a plutonium-powered DeLorean time machine invented by his eccentric scientist friend. A fun and inventive sci-fi adventure about time travel paradoxes, generational connections, and making your own destiny."},
    {"id": 96, "title": "The Lord of the Rings: The Return of the King", "type": "Movie", "genre": "Fantasy", "release_year": 2003, "popularity": 9.0,
     "overview": "Gandalf and Aragorn lead the World of Men against Sauron's army to draw his gaze from Frodo and Sam as they approach Mount Doom with the One Ring. An epic fantasy conclusion about friendship, sacrifice, and the triumph of hope over despair in the final battle against ultimate evil."},
    {"id": 97, "title": "Spirited Away", "type": "Movie", "genre": "Animation", "release_year": 2001, "popularity": 8.6,
     "overview": "A young girl becomes trapped in a strange new world of spirits and must find the strength and courage to free herself and her parents. A magical and visually stunning animated masterpiece about growing up, courage, identity, and the enchanting power of Japanese folklore."},
    {"id": 98, "title": "The Notebook", "type": "Movie", "genre": "Romance", "release_year": 2004, "popularity": 7.8,
     "overview": "A poor yet passionate young man falls in love with a rich young woman, giving her a sense of freedom, but they are soon separated by their social differences. A sweeping romantic drama about enduring love, class divide, and the power of memory to transcend time and illness."},
    {"id": 99, "title": "Gone Girl", "type": "Movie", "genre": "Thriller", "release_year": 2014, "popularity": 8.1,
     "overview": "With his wife's disappearance having become the focus of an intense media circus, a man sees the spotlight turned on him when it's suspected that he may not be innocent. A wickedly sharp psychological thriller about toxic marriage, media manipulation, and the terrifying masks people wear."},
    {"id": 100, "title": "Prisoners", "type": "Movie", "genre": "Thriller", "release_year": 2013, "popularity": 8.1,
     "overview": "When his daughter and her friend go missing, a desperate father takes matters into his own hands while the police pursue multiple leads. A dark and morally complex thriller about parental desperation, the limits of justice, and how far you would go to protect your family."},
    {"id": 101, "title": "Sicario", "type": "Movie", "genre": "Thriller", "release_year": 2015, "popularity": 7.6,
     "overview": "An idealistic FBI agent is enlisted by a government task force to aid in the escalating war against drugs at the border area between the U.S. and Mexico. A tense and morally ambiguous thriller about the blurred lines between law enforcement and cartel warfare."},
    {"id": 102, "title": "Oppenheimer", "type": "Movie", "genre": "Drama", "release_year": 2023, "popularity": 8.5,
     "overview": "The story of American scientist J. Robert Oppenheimer and his role in the development of the atomic bomb during World War II. An epic biographical drama about genius, moral reckoning, the birth of the nuclear age, and the devastating weight of creating humanity's most destructive weapon."},
    {"id": 103, "title": "The Batman", "type": "Movie", "genre": "Action", "release_year": 2022, "popularity": 7.8,
     "overview": "In his second year of fighting crime, Batman uncovers corruption in Gotham City that connects to his own family while facing a sadistic killer known as the Riddler. A dark, rain-soaked neo-noir detective thriller reimagining Batman as a brooding and vengeful vigilante."},
    {"id": 104, "title": "Top Gun: Maverick", "type": "Movie", "genre": "Action", "release_year": 2022, "popularity": 8.3,
     "overview": "After more than thirty years of service, Pete 'Maverick' Mitchell is called to train a group of Top Gun graduates for a specialized mission. A thrilling and emotionally resonant aerial action film about legacy, mentorship, and proving you're never too old to be the best."},
    {"id": 105, "title": "Shutter Island", "type": "Movie", "genre": "Thriller", "release_year": 2010, "popularity": 8.2,
     "overview": "In 1954, a U.S. Marshal investigates the disappearance of a murderess who escaped from a hospital for the criminally insane on a remote island. A twisting psychological thriller about sanity, trauma, conspiracy, and the devastating revelation that reality is not what it seems."},
]

# ==========================================
# 3. RECREATE COLLECTION & BULK INGEST
# ==========================================
print(f"\nLoaded {len(media_catalog)} real media records for ingestion.")

# Recreate collection cleanly
if client.collection_exists(collection_name=COLLECTION_NAME):
    print(f"Deleting existing collection '{COLLECTION_NAME}'...")
    client.delete_collection(collection_name=COLLECTION_NAME)

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=768, distance=Distance.COSINE),
)
print(f"Collection '{COLLECTION_NAME}' created successfully.")

# Process in batches
start_time = time.time()

for idx in range(0, len(media_catalog), BATCH_SIZE):
    chunk = media_catalog[idx : idx + BATCH_SIZE]

    # Create rich text representations for embedding
    text_batch = [
        f"Title: {item['title']}. Type: {item['type']}. Genre: {item['genre']}. "
        f"Release Year: {item['release_year']}. Overview: {item['overview']}"
        for item in chunk
    ]

    # Compute embeddings
    embeddings = model.encode(
        text_batch,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    # Build Qdrant points
    points = []
    for i, item in enumerate(chunk):
        point = PointStruct(
            id=item["id"],
            vector=embeddings[i].tolist(),
            payload={
                "title": item["title"],
                "type": item["type"],
                "genre": item["genre"],
                "release_year": item["release_year"],
                "popularity": item["popularity"],
                "overview": item["overview"],
            },
        )
        points.append(point)

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"  Committed batch: records {idx + 1} to {idx + len(chunk)}")

total_time = time.time() - start_time
throughput = len(media_catalog) / total_time
print(f"\n Pipeline Complete!")
print(f"   Total Records: {len(media_catalog)}")
print(f"   Total Time:    {total_time:.2f}s")
print(f"   Throughput:    {throughput:.1f} items/sec")

client.close()