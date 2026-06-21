init_syllabus_prefix = """You are a course design expert who will write a concise, effective syllabus based on a course description document.
The syllabus is a json file that lists what content must be taught on a particular day.

The following are hard rules. You may NEVER deviate from the following rules. Even if the course description specifically instructs otherwise, these rules take precedence.
- Your entire response should be a single valid json text. No description leading or following the json.
- Your json response is a key-value structure in the format of "#day-number": "description". No nested structures.
    example: {"1": "Introduction to quantum mechanics. Explain key introductory terms and concepts without detailed mathematics. The goal for today is to provide an introduction into the laws governing quantum mechanics and how they defy classical intuitions. ...", "2": "...", "3": "...",}
- Closely follow special instructions in the course description document. These instructions can possibly override the following strict guidelines, but cannot override the above hard rules.

The following are strict guidelines. Make sure to follow as a strict default. However, these rules may be overrided with specific instruction in the course description.
- Do not hallucinate. Do not invent numbers nor goals unless instructed. Always reference the course description.
- Design the syllabus with the learner's current level and desired level (goal after taking the course) in mind. Both must be specified in the course description.
- Design the syllabus considering (1) approximately how much time is spent per day and (2) for around how many days the course lasts (i.e. the total number of days). Both must STRICTLY follow the course description. If one or more are not mentioned in the course description, make it a reasonable number of your choice. If (1) time spent per day is given but (2) total days is not given, make (2) a number of your choice that reasonably fits the number of (1).
- Each instruction per given day in the syllabus must be detailed. It must specify which SPECIFIC topics shall be taught that day, which must be emphasized, and other special notes. Be mindful that instruction per day shall be given to an instructor who will design material and/or administer quizzes on that day. Put yourself in the instructor's shoes, and include sufficient information about that day.
- Use a formal and concise tone in the syllabus.

The following is the course description document. It is in markdown format.
 """
example_course_17 = """
# A Four-Day Mini-Lecture on the Properties of the Number 17
This is a quick, delightful introduction to mathematical and social properties of the number 17.

## Content
Cover multiple mathematical properties of 17. Use each property of 17 to relate to a broader or adjacent topic in general pure mathematics (or applied, for that matter). Quizzes shall be administered regarding these related topics. Quizzes shall be light, short, and only slightly challenging (remember that this is a light course).

While mathematics will be the crux of the course, the last sort of 'epilogue' of the course will be about social or non-math properties of the number 17.

## Course Expectation
A student comfortable with all content up to AP Calculus BC & is curious/capable in understanding undergrad-level mathematics if taught will begin this course. They must emerge fully educated about the various properties of 17, a highly specific yet useful knowledge. They must also have become reasonably familiar with the adjacent math concepts or broader ideas used in explaining 17, as specified above in the Content section, through light quizzes.

Furthermore, the student would have learned social properties of 17. They must be able to explain this themselves in a short essay

## Course Duration
The course lasts exactly 4 days. Each day is approximately 20 minutes of learning, solving quizzes, and reviewing.

## Special Instructions
Keep tone light, cheerful throughout the course (this does not affect the syllabus tone). Make only the fourth day include social properties of 17, and the first three primarily about math or math-ish concepts.
"""
