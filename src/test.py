from agent import Course

def test():
    COURSE_PATH = "~/Documents/pupil-ai/TestCourse"
    course = Course(COURSE_PATH)
    course.init()
    course.write_cd(
        """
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
""")
    course.init_syllabus()

test()

